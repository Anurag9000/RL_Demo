"""Independent paper-metric recomputation from immutable Gazebo truth traces."""
from pathlib import Path
import json
import os
import tempfile
import numpy as np


def publish_json(path, result):
    """Publish a complete JSON file without replacing another run's result."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                     prefix='.'+path.name+'.',delete=False) as stream:
        temporary=Path(stream.name)
        try:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.link(temporary,path)
        finally:
            temporary.unlink()


def score_policy_actions(data, episode_steps, action_contract, transport_contract=None):
    required={'policy_latents','command_samples','command_reasons','command_columns',
              'substeps_per_policy_step','action_limits','first_failure_valid','first_failure_time'}
    if set(data)!=required:
        raise ValueError('incomplete policy action trace')
    latent=np.asarray(data['policy_latents'],dtype=np.float64)
    commands=np.asarray(data['command_samples'],dtype=np.float64)
    reasons=np.asarray(data['command_reasons']).astype(str)
    substeps=int(data['substeps_per_policy_step'])
    limits=np.asarray(data['action_limits'],dtype=np.float64)
    columns=['time','requested_v','requested_w','sent_v','sent_w','measured_v','measured_w','blocked']
    if (substeps<1 or latent.shape!=(episode_steps,2) or commands.shape!=(episode_steps*substeps,8)
            or reasons.shape!=(len(commands),) or data['command_columns'].tolist()!=columns
            or limits.shape!=(2,) or not np.isfinite(limits).all() or (limits<=0).any()
            or not np.isfinite(latent).all() or not np.isfinite(commands).all()
            or np.any(np.diff(commands[:,0])<=0)):
        raise ValueError('invalid policy action trace')
    if action_contract!='signed_tanh_v1':
        raise ValueError('unsupported action trace contract')
    requested=np.repeat(np.tanh(latent)*limits,substeps,axis=0)
    if not np.allclose(commands[:,1:3],requested,rtol=1e-6,atol=1e-8):
        raise ValueError('policy action mapping disagrees with recorded commands')
    policy=reasons=='policy_only'; collision=reasons=='collision'
    if not np.all(policy|collision):
        raise ValueError('unexpected policy command reason')
    if transport_contract in (None,'raw_v1'):
        expected_sent=commands[:,1:3]
    elif transport_contract=='robotis_ros2_centistep_v1':
        expected_sent=np.trunc(commands[:,1:3]*100.)/100.
    else:
        raise ValueError('unsupported transport trace contract')
    if (not np.allclose(expected_sent[policy],commands[policy,3:5],rtol=0.,atol=1e-8)
            or np.any(commands[policy,7]!=0)):
        raise ValueError('policy command changed before collision')
    if np.any(collision):
        failure_valid=bool(data['first_failure_valid'])
        failure_time=float(data['first_failure_time'])
        if (not failure_valid or not np.isfinite(failure_time)
                or np.any(commands[collision,0]<=failure_time)
                or np.any(commands[collision,3:5]!=0) or np.any(commands[collision,7]!=1)):
            raise ValueError('invalid post-collision stop record')
    return {'decision_steps':episode_steps,'policy_substeps':int(policy.sum()),
            'post_collision_stop_substeps':int(collision.sum()),'verified':True}


def score_policy_observations(data, robot_times, humans):
    required={'observation_samples','observation_columns','observed_positions','observed_visible',
              'gst_forecasts','gst_forecast_valid','cv_forecasts','cv_forecast_valid'}
    if set(data)!=required:
        raise ValueError('incomplete policy observation trace')
    samples=np.asarray(data['observation_samples'],dtype=np.float64)
    positions=np.asarray(data['observed_positions'],dtype=np.float64)
    visible=np.asarray(data['observed_visible'])
    gst=np.asarray(data['gst_forecasts'],dtype=np.float64)
    cv=np.asarray(data['cv_forecasts'],dtype=np.float64)
    gv=np.asarray(data['gst_forecast_valid'])
    cvv=np.asarray(data['cv_forecast_valid'])
    steps=len(robot_times)-1;slots=humans.shape[1]
    columns=['decision_time','detection_time','stamp_valid','fault','reused','visible_count']
    if (samples.shape!=(steps,6) or data['observation_columns'].tolist()!=columns
            or positions.shape!=(steps,slots,2) or visible.shape!=(steps,slots)
            or gst.shape!=(steps,slots,5,2) or cv.shape!=(steps,slots,5,2)
            or gv.shape!=(steps,slots) or cvv.shape!=(steps,slots)
            or not all(np.isfinite(x).all() for x in (samples,positions,gst,cv))
            or not np.all(np.isin(samples[:,2:5],[0.,1.]))
            or not np.allclose(samples[:,0],robot_times[:-1],rtol=0.,atol=1e-6)
            or not np.array_equal(samples[:,5],visible.astype(bool).sum(axis=1))
            or np.any(samples[:,3]*samples[:,4])):
        raise ValueError('invalid policy observation trace')
    usable=(samples[:,2]==1)&(samples[:,3]==0)
    age=samples[usable,0]-samples[usable,1]
    return {'decision_steps':steps,'fault_frames':int(samples[:,3].sum()),
            'reused_frames':int(samples[:,4].sum()),'usable_timestamp_frames':int(usable.sum()),
            'mean_age_s':float(age.mean()) if len(age) else None,
            'max_age_s':float(age.max()) if len(age) else None,
            'future_timestamp_frames':int((age < -1e-6).sum()),'verified':True}


def score_trace_file(path):
    """Recompute paper ITR/SD without calling the online metric implementation."""
    path=Path(path)
    with np.load(path,allow_pickle=False) as trace:
        robot=np.asarray(trace['robot_positions'],dtype=np.float64)
        humans=np.asarray(trace['human_positions'],dtype=np.float64)
        radii=np.asarray(trace['human_radii'],dtype=np.float64)
        human_ids=np.asarray(trace['human_ids']).astype(str)
        robot_times=np.asarray(trace['robot_times'],dtype=np.float64)
        human_times=np.asarray(trace['human_times'],dtype=np.float64)
        robot_radius=float(trace['robot_radius'])
        future_steps=int(trace['future_steps'])
        episode_steps=int(trace['episode_steps'])
        policy_dt=float(trace['policy_dt'])
        metadata={k:trace[k].item() for k in ('scenario_id','scenario_index','split','seed','lane','episode_number','profile_sha256','checkpoint_sha256','checkpoint_manifest_sha256','detector_sha256','model_sdf_sha256','worker_sha256','waffle_paper_policy_only','waffle_reward_contract','waffle_tracking_contract','waffle_action_contract','waffle_transport_contract','waffle_attention_contract','waffle_observation_contract') if k in trace}
        online_itr=float(trace['online_itr']) if 'online_itr' in trace else None
        online_sd_valid=bool(trace['online_sd_valid']) if 'online_sd_valid' in trace else None
        online_sd=float(trace['online_sd_m']) if online_sd_valid else None
        action_data={k:np.asarray(trace[k]) for k in ('policy_latents','command_samples','command_reasons','command_columns','substeps_per_policy_step','action_limits','first_failure_valid','first_failure_time') if k in trace}
        observation_data={k:np.asarray(trace[k]) for k in ('observation_samples','observation_columns','observed_positions','observed_visible','gst_forecasts','gst_forecast_valid','cv_forecasts','cv_forecast_valid') if k in trace}
    mode=metadata.get('waffle_paper_policy_only')
    reward_contract=metadata.get('waffle_reward_contract') or None
    tracking=metadata.get('waffle_tracking_contract') or None
    action=metadata.get('waffle_action_contract') or None
    transport=metadata.get('waffle_transport_contract') or None
    attention=metadata.get('waffle_attention_contract') or None
    observation=metadata.get('waffle_observation_contract') or None
    if mode is not None and type(mode) is not bool:
        raise ValueError(f'{path}: invalid policy-only mode')
    if observation is not None and not isinstance(observation,str):
        raise ValueError(f'{path}: invalid observation contract')
    if attention is not None and not isinstance(attention,str):
        raise ValueError(f'{path}: invalid attention contract')
    if transport is not None and not isinstance(transport,str):
        raise ValueError(f'{path}: invalid transport contract')
    if action is not None and not isinstance(action,str):
        raise ValueError(f'{path}: invalid action contract')
    if reward_contract is not None and not isinstance(reward_contract,str):
        raise ValueError(f'{path}: invalid reward contract')
    if tracking is not None and not isinstance(tracking,str):
        raise ValueError(f'{path}: invalid tracking contract')
    if robot.ndim!=2 or robot.shape[1]!=2 or not np.isfinite(robot).all():
        raise ValueError(f'{path}: invalid robot truth trace')
    if humans.ndim!=3 or humans.shape[2]!=2 or not np.isfinite(humans).all():
        raise ValueError(f'{path}: invalid human truth trace')
    if episode_steps<1 or robot.shape[0]!=episode_steps+1 or future_steps<1:
        raise ValueError(f'{path}: inconsistent episode length/horizon')
    if humans.shape[1]!=len(radii) or humans.shape[1]!=len(human_ids) or humans.shape[1]<1 or len(set(human_ids.tolist()))!=len(human_ids) or not np.isfinite(radii).all() or (radii<=0).any():
        raise ValueError(f'{path}: invalid human radii/IDs/slots')
    if not np.isfinite(robot_radius) or robot_radius<=0 or humans.shape[0]<episode_steps+future_steps:
        raise ValueError(f'{path}: incomplete future truth horizon')
    if (not np.isfinite(policy_dt) or policy_dt<=0 or robot_times.shape!=(episode_steps+1,)
            or human_times.shape!=(humans.shape[0],) or not np.isfinite(robot_times).all()
            or not np.isfinite(human_times).all()):
        raise ValueError(f'{path}: invalid simulator timestamps or policy interval')
    if np.any(np.diff(robot_times)<=0) or np.any(np.diff(human_times)<=0):
        raise ValueError(f'{path}: nonmonotonic simulator timestamps')
    tolerance=max(1e-6,policy_dt*1e-5)
    required_human_frames=episode_steps+future_steps
    if (not np.allclose(human_times[:episode_steps+1],robot_times,rtol=0.,atol=tolerance)
            or not np.allclose(np.diff(robot_times),policy_dt,rtol=0.,atol=tolerance)
            or not np.allclose(np.diff(human_times[:required_human_frames]),policy_dt,rtol=0.,atol=tolerance)
            or abs((human_times[required_human_frames-1]-robot_times[-1])-(future_steps-1)*policy_dt)>tolerance):
        raise ValueError(f'{path}: simulator timestamps do not cover the policy interval and complete future horizon')
    overlap_limit=radii+robot_radius
    event_count=0
    social_distance_sum=0.0
    for decision in range(episode_steps):
        robot_xy=robot[decision]
        future_xy=humans[decision+1:decision+1+future_steps]
        future_separation=np.sqrt(np.sum((future_xy-robot_xy)**2,axis=-1))
        if np.any(future_separation<overlap_limit[None,:]):
            current_separation=np.sqrt(np.sum((humans[decision]-robot_xy)**2,axis=-1))
            social_distance_sum+=float(np.min(current_separation))
            event_count+=1
    action_check=score_policy_actions(action_data,episode_steps,action,transport) if action_data else None
    observation_check=score_policy_observations(observation_data,robot_times,humans) if observation_data else None
    if observation_check is not None:
        from .forecast_age import compare_time_alignment
        observation_check['forecast_age_comparison']=compare_time_alignment(observation_data,humans,policy_dt)
    result=dict(path=str(path),scenario_id=str(metadata.get('scenario_id','')),
        scenario_index=int(metadata.get('scenario_index',-1)),split=str(metadata.get('split','')),
        seed=int(metadata.get('seed',-1)),
        profile_sha256=str(metadata.get('profile_sha256','')),
        checkpoint_sha256=str(metadata.get('checkpoint_sha256','')),
        checkpoint_manifest_sha256=str(metadata.get('checkpoint_manifest_sha256','')),
        detector_sha256=str(metadata.get('detector_sha256','')),
        model_sdf_sha256=str(metadata.get('model_sdf_sha256','')),
        worker_sha256=str(metadata.get('worker_sha256','')),waffle_paper_policy_only=mode,
        waffle_reward_contract=reward_contract,waffle_tracking_contract=tracking,waffle_action_contract=action,waffle_transport_contract=transport,waffle_attention_contract=attention,waffle_observation_contract=observation,episode_steps=episode_steps,
        human_ids=human_ids.tolist(),robot_time_start=float(robot_times[0]),
        robot_time_end=float(robot_times[-1]),human_time_end=float(human_times[-1]),
        intrusion_steps=event_count,itr=event_count/episode_steps,
        sd_sum_m=social_distance_sum,sd_count=event_count,
        sd_m=social_distance_sum/event_count if event_count else None,
        online_itr=online_itr,online_sd_m=online_sd,policy_action_trace=action_check,policy_observation_trace=observation_check)
    if online_itr is not None:
        result['online_parity']=(abs(result['itr']-online_itr)<=1e-12 and
            ((online_sd is None and result['sd_m'] is None) or
             (online_sd is not None and result['sd_m'] is not None and abs(result['sd_m']-online_sd)<=1e-6)))
    return result


def score_trace_directory(directory):
    files=sorted(Path(directory).glob('*.npz'))
    if not files:
        raise ValueError(f'no trace .npz files in {directory}')
    episodes=[score_trace_file(p) for p in files]
    for key in ('split','seed','profile_sha256','checkpoint_sha256','checkpoint_manifest_sha256',
                'detector_sha256','model_sdf_sha256','worker_sha256',
                'waffle_paper_policy_only','waffle_reward_contract','waffle_tracking_contract','waffle_action_contract','waffle_transport_contract','waffle_attention_contract','waffle_observation_contract'):
        if len({episode[key] for episode in episodes})!=1:
            raise ValueError(f'mixed trace provenance for {key} in {directory}')
    events=sum(x['intrusion_steps'] for x in episodes)
    sd_sum=sum(x['sd_sum_m'] for x in episodes)
    return dict(trace_count=len(episodes),episodes=episodes,
        mean_episode_itr=float(np.mean([x['itr'] for x in episodes])),
        intrusion_steps=events,episode_steps=sum(x['episode_steps'] for x in episodes),
        pooled_sd_m=sd_sum/events if events else None,
        all_online_parity=all(x.get('online_parity',False) for x in episodes))


def verify_trace_contract(offline, policy_only, tracking_contract, action_contract=None, transport_contract=None, attention_contract=None, observation_contract=None, reward_contract=None):
    for episode in offline['episodes']:
        if episode['waffle_paper_policy_only'] is not policy_only:
            raise RuntimeError('Saved trace policy-only mode differs from evaluation')
        if episode['waffle_reward_contract'] != reward_contract:
            raise RuntimeError('Saved trace reward contract differs from evaluation')
        if episode['waffle_tracking_contract'] != tracking_contract:
            raise RuntimeError('Saved trace tracking contract differs from evaluation')
        if episode['waffle_action_contract'] != action_contract:
            raise RuntimeError('Saved trace action contract differs from evaluation')
        if episode['waffle_transport_contract'] != transport_contract:
            raise RuntimeError('Saved trace transport contract differs from evaluation')
        if episode['waffle_attention_contract'] != attention_contract:
            raise RuntimeError('Saved trace attention contract differs from evaluation')
        if episode['waffle_observation_contract'] != observation_contract:
            raise RuntimeError('Saved trace observation contract differs from evaluation')



def verify_policy_observation_counts(episode_metrics, offline):
    """Match online fault/reuse counts to the saved decision observations."""
    episodes=offline['episodes']
    traces={row['scenario_id']:row for row in episodes}
    if len(traces)!=len(episodes) or len(episodes)!=len(episode_metrics):
        raise RuntimeError('Observation trace scenario counts differ')
    seen=set()
    for episode in episode_metrics:
        scenario=episode.get('scenario_id')
        if scenario not in traces or scenario in seen:
            raise RuntimeError('Observation trace scenario IDs differ')
        seen.add(scenario)
        observation=traces[scenario].get('policy_observation_trace')
        if not observation or not observation.get('verified'):
            raise RuntimeError('Missing verified policy observation trace')
        for reported,scored in (('observation_fault_frames','fault_frames'),
                                ('observation_reuse_frames','reused_frames')):
            if episode.get(reported)!=observation[scored]:
                raise RuntimeError('Observation count disagrees with decision trace: '+reported)


def verify_and_apply_offline_metrics(episode_metrics, offline, online_aggregate, atol=1e-6):
    """Check float32 online aggregates against traces, then publish trace scores."""
    if len(episode_metrics)!=offline['trace_count'] or len(offline['episodes'])!=len(episode_metrics):
        raise RuntimeError('saved truth trace count does not match completed episodes')
    if not offline['all_online_parity']:
        raise RuntimeError('per-episode online/offline paper-metric parity check failed')
    if abs(float(offline['mean_episode_itr'])-float(online_aggregate['paper_itr']))>atol:
        raise RuntimeError('offline and online ITR aggregates disagree')
    online_sd=online_aggregate['paper_sd_m']
    offline_sd=offline['pooled_sd_m']
    if (online_sd is None)!=(offline_sd is None) or (online_sd is not None and abs(float(online_sd)-float(offline_sd))>atol):
        raise RuntimeError('offline and online SD aggregates disagree')
    by_scenario={}
    for scored in offline['episodes']:
        scenario_id=scored['scenario_id']
        if not scenario_id or scenario_id in by_scenario:
            raise RuntimeError('offline traces have missing or duplicate scenario IDs')
        by_scenario[scenario_id]=scored
    seen=set()
    for episode in episode_metrics:
        scenario_id=episode.get('scenario_id')
        if scenario_id not in by_scenario or scenario_id in seen:
            raise RuntimeError('completed episode IDs do not exactly match unique offline traces')
        seen.add(scenario_id)
        scored=by_scenario[scenario_id]
        episode.update(paper_itr=scored['itr'],paper_sd_m=scored['sd_m'],
            paper_intrusion_steps=scored['intrusion_steps'],paper_episode_steps=scored['episode_steps'],
            paper_sd_sum_m=scored['sd_sum_m'],paper_sd_count=scored['sd_count'])
    if seen!=set(by_scenario):
        raise RuntimeError('offline traces contain cases absent from evaluator results')
    return offline['mean_episode_itr'],offline['pooled_sd_m']


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace-dir',required=True)
    parser.add_argument('--output',default=None)
    args=parser.parse_args(argv)
    result=score_trace_directory(args.trace_dir)
    payload=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        out=Path(args.output)
        publish_json(out,result)
    print(payload)


if __name__=='__main__':
    main()
