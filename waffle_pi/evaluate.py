"""Deterministic actor evaluation on reference or batched Waffle simulation."""
from collections import Counter
import json
import math
from pathlib import Path
import time
import torch


def run(args):
    from .quality import wilson
    from crowd_nav.configs.config import Config
    from rl.networks.model import Policy
    if not args.waffle_pi or args.waffle_eval_episodes < 1:
        raise ValueError("Use --waffle-pi and a positive evaluation count")
    if args.num_processes<1:
        raise ValueError("Evaluation requires at least one worker")
    output=Path(args.waffle_eval_json) if args.waffle_eval_json else None
    if output is not None and output.exists():
        raise FileExistsError(output)
    from gazebo_sim.hardware import bind_rank
    bind_rank()
    torch.set_num_threads(args.num_threads)
    if args.cuda:
        torch.backends.cuda.matmul.allow_tf32=bool(args.tf32)
        torch.backends.cudnn.allow_tf32=bool(args.tf32)
    config=Config(args)
    tensor=bool(args.waffle_live_orca or args.waffle_replay or args.waffle_gazebo)
    if args.waffle_live_orca and args.waffle_replay:
        raise ValueError("Select one tensor environment")
    b=min(args.num_processes,args.waffle_eval_episodes) if tensor else 1
    args.num_processes=config.env.num_processes=b
    config.args=args
    device=torch.device('cuda' if args.cuda else 'cpu')
    config.training.device=str(device)
    torch.manual_seed(args.seed)
    if args.waffle_gazebo:
        from gazebo_sim.vector_env import make_gazebo
        env=make_gazebo(config,args,device)
    elif tensor:
        from .replay import make_replay
        env=make_replay(config,args,device)
    else:
        import crowd_sim
        from rl.networks.envs import make_vec_envs
        env=make_vec_envs(args.env_name,args.seed,1,args.gamma,None,device,
                         True,config=config,pretext_wrapper=True)
    try:
        from .checkpoints import check_gst_identity,load_weights
        from .native import check_checkpoint,profile_contract
        manifest=check_checkpoint(args.load_path,args.waffle_native_action,
                                  profile_contract(args) if args.waffle_native_action else None)
        check_gst_identity(manifest.get('waffle_gst_identity'),getattr(args,'waffle_gst_identity',None),
                           required=getattr(args,'waffle_paper_policy_only',False))
        if manifest.get('waffle_gazebo_image_id') and manifest['waffle_gazebo_image_id']!=getattr(args,'waffle_gazebo_image_id',None):
            raise ValueError('Gazebo container image differs from the training manifest')

        for key in ('use_self_attn','use_hr_attn'):
            if key in manifest:
                setattr(args,key,manifest[key])
        model=Policy(env.observation_space.spaces,env.action_space,
                     base=config.robot.policy,base_kwargs=args).to(device)
        model.load_state_dict(load_weights(args.load_path,device),strict=True)
        model.eval()
        obs=env.reset()
        hidden={'human_node_rnn':torch.zeros(b,1,args.human_node_rnn_size,device=device),
                'human_human_edge_rnn':torch.zeros(b,1,args.human_human_edge_rnn_size,device=device)}
        masks=torch.zeros(b,1,device=device)
        outcomes,rewards=Counter(),[]
        total=torch.zeros(b,device=device)
        steps=0
        interventions=0
        counted_transitions=0
        episode_metrics=[]
        reward_history=[[] for _ in range(b)]
        scenario_ids=set()
        travel=torch.zeros(b,device=device)
        turns=torch.zeros_like(travel)
        duration=torch.zeros_like(travel)
        intrusion=torch.zeros_like(travel)
        minimum=torch.full_like(travel,float('inf'))
        minimum_wall=torch.full_like(travel,float('inf'))
        initial_distance=torch.zeros_like(travel)
        gate_ticks=torch.zeros_like(travel)
        quota=torch.full((b,),args.waffle_eval_episodes//b,device=device,dtype=torch.long)
        quota[:args.waffle_eval_episodes%b]+=1
        completed=torch.zeros_like(quota)
        if args.waffle_gazebo:
            env.venv.set_eval_quotas(quota.detach().cpu().numpy())
        start=time.perf_counter()
        limit=args.waffle_eval_episodes*(int(config.env.time_limit/config.env.time_step)+5)
        with torch.no_grad():
            while len(rewards)<args.waffle_eval_episodes:
                if steps>=limit:
                    raise RuntimeError("Evaluation exceeded maximum transition rounds")
                _,action,_,hidden=model.act(obs,hidden,masks,deterministic=True)
                obs,reward,done,infos=env.step(action)
                total=total+reward.to(device).reshape(b)
                done=torch.as_tensor(done,device=device,dtype=torch.bool)
                masks=(~done).float().unsqueeze(-1)
                if args.waffle_gazebo:
                    masks=masks*(~env.venv.policy_reset).float().unsqueeze(-1)
                active=completed<quota
                if getattr(args,'waffle_paper_policy_only',False):
                    terms=env.last_reward_terms
                    base=terms['base'].detach().cpu().tolist()
                    predicted=terms['forecast'].detach().cpu().tolist()
                    for lane,is_active in enumerate(active.detach().cpu().tolist()):
                        if is_active:
                            reward_history[lane].append({'base':float(base[lane]),'forecast':float(predicted[lane])})
                counted_transitions+=int(active.sum().item())
                accepted=done&active
                if tensor:
                    if args.waffle_native_action:
                        interventions+=int((env.venv.intervened&active).sum().item())
                    venv=env.venv
                    initial_distance=torch.where(duration==0,venv.last_goal_distance,initial_distance)
                    duration+=config.env.time_step
                    travel+=venv.last_path
                    turns+=venv.last_turn
                    intrusion+=(venv.last_clearance<config.reward.discomfort_dist).float()*config.env.time_step
                    minimum=torch.minimum(minimum,venv.last_clearance)
                    minimum_wall=torch.minimum(minimum_wall,venv.last_static_clearance)
                    gate_ticks+=venv.intervened.float()
                    codes=venv.outcome
                    for i in accepted.nonzero().flatten().tolist():
                        scenario_ids.add(venv.last_scenario_ids[i])
                        shortest=float(initial_distance[i])
                        actual=float(travel[i])
                        success=int(codes[i])==1
                        episode=dict(success=success,path_m=actual,time_s=float(duration[i]),
                            rotation_rad=float(turns[i]),min_human_clearance_m=float(minimum[i]),
                            min_wall_clearance_m=float(minimum_wall[i]),intrusion_s=float(intrusion[i]),
                            gate_fraction=float(gate_ticks[i])*config.env.time_step/float(duration[i]),
                            straight_line_spl=float(success)*shortest/max(shortest,actual,1e-8),
                            final_goal_distance_m=float(venv.last_goal_distance_after[i]))
                        if getattr(args,'waffle_paper_policy_only',False):
                            terms=reward_history[i]
                            base_sum=sum(x['base'] for x in terms)
                            forecast_sum=sum(x['forecast'] for x in terms)
                            if len(terms)!=round(float(duration[i])/config.env.time_step) or not math.isclose(
                                    base_sum+forecast_sum,float(total[i]),rel_tol=1e-5,abs_tol=1e-4):
                                raise RuntimeError('Reward component trace disagrees with episode total')
                            episode.update(reward_components=terms,base_reward_sum=base_sum,
                                           forecast_reward_sum=forecast_sum)
                            reward_history[i]=[]
                        if args.waffle_gazebo:
                            paper_itr=float(venv.paper_itr[i])
                            paper_sd=float(venv.paper_sd_m[i])
                            case=venv.cases[int(venv.last_scenario[i])]
                            episode.update(worker_contact=bool(venv.last_worker_contact[i]),
                                worker_tilt=bool(venv.last_worker_tilt[i]),
                                observation_fault_frames=int(venv.last_observation_fault_frames[i]),
                                observation_reuse_frames=int(venv.last_observation_reuse_frames[i]),
                                detection_overflow_frames=int(venv.last_detection_overflow_frames[i]),
                                outcome=int(codes[i]),scenario_family=case.get('family','legacy'),
                                human_envelope_overlap=bool(venv.last_human_overlap[i]),
                                wall_envelope_overlap=bool(venv.last_wall_overlap[i]),
                                paper_itr=paper_itr,
                                paper_itr_percent=100.0*paper_itr,
                                paper_sd_m=paper_sd if math.isfinite(paper_sd) else None,
                                paper_intrusion_steps=int(venv.paper_intrusion_steps[i]),
                                paper_episode_steps=int(venv.paper_episode_steps[i]),
                                paper_sd_sum_m=float(venv.paper_sd_sum_m[i]),
                                paper_sd_count=int(venv.paper_sd_count[i]),
                                scenario_id=venv.last_scenario_ids[i])
                        episode_metrics.append(episode)
                    for t in (travel,turns,duration,intrusion,initial_distance,gate_ticks):
                        t.masked_fill_(done,0.)
                    minimum.masked_fill_(done,float('inf'))
                    minimum_wall.masked_fill_(done,float('inf'))
                    finished=list(zip(codes[accepted].cpu().tolist(),total[accepted].cpu().tolist()))
                    for code,value in finished:
                        outcomes[{1:'ReachGoal',2:'Collision',3:'Timeout'}[code]]+=1
                        rewards.append(value)
                elif bool(done[0]):
                    outcomes[type(infos[0]['info']).__name__]+=1
                    rewards.append(float(total[0]))
                completed+=accepted.long()
                total=torch.where(done,0.,total)
                steps+=1
        elapsed=time.perf_counter()-start
        result={'waffle_paper_policy_only':bool(getattr(args, 'waffle_paper_policy_only', False)),
                'waffle_reward_contract':getattr(args, 'waffle_reward_contract', None),
                'checkpoint_reward_contract':manifest.get('waffle_reward_contract'),
                'waffle_tracking_contract':getattr(args, 'waffle_tracking_contract', None),
                'waffle_action_contract':getattr(args, 'waffle_action_contract', None),
                'waffle_attention_contract':getattr(args, 'waffle_attention_contract', None),
                'waffle_observation_contract':getattr(args, 'waffle_observation_contract', None),
                'waffle_transport_contract':getattr(args, 'waffle_transport_contract', None),
                'episodes':len(rewards),'outcomes':dict(outcomes),
                'success_rate':outcomes['ReachGoal']/len(rewards),
                'collision_rate':outcomes['Collision']/len(rewards),
                'timeout_rate':outcomes['Timeout']/len(rewards),
                'mean_reward':sum(rewards)/len(rewards),'seed':args.seed,
                'gate_intervention_fraction':interventions/counted_transitions if args.waffle_native_action else None,
                'backend':'gazebo' if args.waffle_gazebo else 'live_tensor' if args.waffle_live_orca else 'replay' if args.waffle_replay else 'reference',
                'transitions_per_sec':counted_transitions/elapsed,'counted_transitions':counted_transitions,'elapsed_s':elapsed}
        result['success_ci95']=wilson(outcomes['ReachGoal'],len(rewards))
        result['collision_ci95']=wilson(outcomes['Collision'],len(rewards))
        if episode_metrics:
            import numpy as np
            result['scene_split']=args.waffle_scene_split
            if args.waffle_gazebo:
                result['perception_count_definition']='Counts are decision observations per episode, including the initial observation and excluding the unused terminal observation; reuse counts repeated but fresh observations; overflow counts observations with more detections than slots or unresolved tracker overflow.'
                for key in ('observation_fault_frames','observation_reuse_frames','detection_overflow_frames'):
                    result['total_'+key]=sum(e[key] for e in episode_metrics)
                    result['episodes_with_'+key]=sum(e[key]>0 for e in episode_metrics)
            result['unique_scenarios']=len(scenario_ids)
            result['episode_metrics']=episode_metrics
            for k in ('path_m','time_s','rotation_rad','intrusion_s','straight_line_spl','final_goal_distance_m'):
                result['mean_'+k]=float(np.mean([e[k] for e in episode_metrics]))
            result['mean_all_episode_path_m']=result['mean_path_m']
            result['mean_all_episode_time_s']=result['mean_time_s']
            from .paper_metrics import aggregate_success_navigation_metrics, paper_outcome_percentages
            result.update(paper_outcome_percentages(outcomes, len(episode_metrics)))
            result.update(aggregate_success_navigation_metrics(episode_metrics))
            result['paper_navigation_metric_definition']='NT and PL are mean simulated time and Gazebo truth path length over successful episodes only; both are null when there are no successes. mean_time_s and mean_path_m retain all-outcome means.'
            for k in ('min_human_clearance_m','min_wall_clearance_m'):
                result['p05_'+k]=float(np.quantile([e[k] for e in episode_metrics],.05))
            result['gate_episode_fraction']=sum(e['gate_fraction']>0 for e in episode_metrics)/len(episode_metrics)
            if args.waffle_gazebo:
                result['collision_signals']={key:sum(e[key] for e in episode_metrics)
                    for key in ('worker_contact','worker_tilt','human_envelope_overlap','wall_envelope_overlap')}
                result['worker_contact_includes_tilt']=not args.waffle_obstacle_policy
                result['scenario_families']={}
                for family in sorted({e['scenario_family'] for e in episode_metrics}):
                    rows=[e for e in episode_metrics if e['scenario_family']==family]
                    n=len(rows)
                    reached=sum(e['success'] for e in rows)
                    crashed=sum(e['outcome']==2 for e in rows)
                    result['scenario_families'][family]=dict(episodes=n,
                        success_rate=reached/n,collision_rate=crashed/n,
                        p05_min_human_clearance_m=float(np.quantile([e['min_human_clearance_m'] for e in rows],.05)),
                        p05_min_wall_clearance_m=float(np.quantile([e['min_wall_clearance_m'] for e in rows],.05)),
                        mean_paper_itr=float(np.mean([e['paper_itr'] for e in rows])),
                        mean_straight_line_spl=float(np.mean([e['straight_line_spl'] for e in rows])))
                from .paper_metrics import aggregate_intrusion_metrics
                pooled=aggregate_intrusion_metrics([{
                    'paper_itr':e['paper_itr'],
                    'paper_intrusion_steps':e['paper_intrusion_steps'],
                    'paper_episode_steps':e['paper_episode_steps'],
                    'paper_sd_sum_m':e['paper_sd_sum_m'],
                } for e in episode_metrics])
                result['mean_paper_itr']=pooled['paper_itr']
                result['paper_sd_intrusion_steps']=pooled['paper_intrusion_steps']
                result['mean_paper_sd_m']=pooled['paper_sd_m']
                result['paper_metric_definition']='ITR is the unweighted mean across episodes of each episode fraction whose robot center intrudes into any human ground-truth position from t+1 through t+5; SD is the pooled mean current-time closest-human center distance over intrusion timesteps.'
                from .offline_metrics import score_trace_directory,verify_and_apply_offline_metrics,verify_trace_contract,verify_policy_observation_counts
                trace_dir=env.venv.eval_trace_dir
                offline=score_trace_directory(trace_dir)
                manifest_sha=env.venv.eval_hashes['checkpoint_manifest_sha256']
                if getattr(args,'waffle_paper_policy_only',False):
                    if not manifest_sha or any(e['checkpoint_manifest_sha256']!=manifest_sha for e in offline['episodes']):
                        raise RuntimeError('Missing or mismatched checkpoint manifest in traces')
                    result['checkpoint_manifest_sha256']=manifest_sha
                verify_trace_contract(offline,bool(getattr(args,'waffle_paper_policy_only',False)),
                                      getattr(args,'waffle_tracking_contract',None),
                                      getattr(args,'waffle_action_contract',None),
                                      getattr(args,'waffle_transport_contract',None),
                                      getattr(args,'waffle_attention_contract',None),
                                      getattr(args,'waffle_observation_contract',None),
                                      getattr(args,'waffle_reward_contract',None))
                if getattr(args,'waffle_paper_policy_only',False):
                    if any(not e['policy_action_trace'] or not e['policy_action_trace']['verified'] for e in offline['episodes']):
                        raise RuntimeError('Missing verified policy action trace')
                    result['policy_action_trace_verified']=True
                    if any(not e['policy_observation_trace'] or not e['policy_observation_trace']['verified'] for e in offline['episodes']):
                        raise RuntimeError('Missing verified policy observation trace')
                    verify_policy_observation_counts(episode_metrics,offline)
                    result['policy_observation_trace_verified']=True
                    result['observation_age_s']=[dict(scenario_id=e['scenario_id'],**e['policy_observation_trace']) for e in offline['episodes']]
                    result['forecast_age_comparison_definition']='Diagnostic only: match visible tracks to same-tick world truth, compare raw GST with time-shifted GST using linear interpolation and constant-velocity extrapolation beyond its horizon; localization error is included.'
                forecast_totals=Counter()
                for path in sorted(trace_dir.glob('*.forecast.json')):
                    forecast_totals.update(json.loads(path.read_text()))
                if args.waffle_obstacle_policy or getattr(args,'waffle_paper_policy_only',False):
                    if len(list(trace_dir.glob('*.forecast.json')))!=len(episode_metrics):
                        raise RuntimeError('Missing forecast scoring for evaluation')
                    paired=forecast_totals['paired_forecasts']
                    result['forecast_quality']={**forecast_totals,
                        'match_distance_m':.5,
                        'frame_definition':'Tracks and forecasts are in odometry coordinates compared to world-frame truth. Odometry is initialized from the scenario start pose; accumulated localization error contributes to matching and forecast error.',
                        **{f'{mode}_{metric}_m':forecast_totals[f'{mode}_{metric}_sum_m']/paired if paired else None
                           for mode in ('gst','cv','persistence') for metric in ('ade','fde')}}
                paper_itr,paper_sd=verify_and_apply_offline_metrics(episode_metrics,offline,pooled)
                result['mean_paper_itr']=paper_itr
                result['mean_paper_itr_percent']=100.0*paper_itr
                result['mean_paper_sd_m']=paper_sd
                result['paper_trace_dir']=str(trace_dir)
                result['paper_trace_count']=offline['trace_count']
                result['paper_trace_offline_verification']={
                    'passed':True,'mean_episode_itr':offline['mean_episode_itr'],
                    'pooled_sd_m':offline['pooled_sd_m'],'intrusion_steps':offline['intrusion_steps'],
                    'episode_steps':offline['episode_steps']}
        if getattr(args,'waffle_gst_identity',None):
            result['forecast_mode']=args.waffle_forecast_mode
            result['gst_identity']=args.waffle_gst_identity
            result['checkpoint_gst_identity']=manifest.get('waffle_gst_identity')
        if getattr(args,'waffle_gazebo_image_id',None):
            result['gazebo_image_id']=args.waffle_gazebo_image_id
        if getattr(args,'waffle_random_goal_contract',None):
            result['random_goal_contract']=args.waffle_random_goal_contract
            result['checkpoint_random_goal_contract']=manifest.get('waffle_random_goal_contract')
        print(json.dumps(result,indent=2,allow_nan=False))
        if output is not None:
            from .offline_metrics import publish_json
            publish_json(output,result)
    finally:
        env.close()
