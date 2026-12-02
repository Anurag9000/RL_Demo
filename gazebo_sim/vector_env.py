
"""Gazebo-backed recurrent PPO environment, using actual simulated LDS scans.

Ground truth is restricted to reward, termination and the pedestrian model.
The policy receives encoder odometry, shared detector and tracker output.
One synchronous batch of on-policy decisions; failures abort, never fabricate
observations or rewards. Physics stepping occurs concurrently across worlds.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
import time
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import numpy as np
import torch
from rl.vec_env import VecEnv
from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
from waffle_pi.spaces import spaces
from waffle_pi.native import native_twist
from waffle_pi.safety import directional_command,safe_command,scan_coverage
from waffle_pi.obstacle_scan import SECTORS,scan_features,scan_points
from waffle_pi.detector_engine import DetectorEngine
from waffle_pi.scan_geometry import ScanGeometry
from waffle_pi.tracking import Tracker,TrajectoryHistory
from waffle_pi.orca_tensor import orca_velocity
from waffle_pi.fidelity import disk_clearance
from waffle_pi.scene import scene_tensors,constrain_human_step
from waffle_pi.quality import navigation_reward
from waffle_pi.paper_metrics import intrusion_metrics
from waffle_pi.human_dynamics import update_human_goals
from waffle_pi.static_route import StaticRoute
from .world import validate_gazebo_profile,source_digest,write_case
from .worker import Worker


class PerWorld:
    def __init__(self,config,args,device,root,index,worker_factory=Worker,detector_factory=DetectorEngine):
        self.cfg,self.args,self.device=config,args,device
        self.profile=config.fidelity
        self.human_dynamics=self.profile.get('human_dynamics')
        self.g=self.profile['gazebo']
        self.obstacle_policy=self.g.get('obstacle_policy',False)
        self.laser=self.profile['laser']
        self.root=Path(root)/str(index)
        self.root.mkdir(parents=True,exist_ok=True)
        self.worker_factory=worker_factory
        self.detector_factory=detector_factory
        self.worker=self.detector=None
        self.n=config.sim.human_num
        self.gate_dt=self.g['gate_dt']
        self.waypoint_dwell_ticks=round(self.g.get('pedestrian_waypoint_dwell_s',0)/config.env.time_step)
        self.physics_iterations=round(self.gate_dt/self.g['physics_dt'])
        self.substeps=round(config.env.time_step/self.gate_dt)
        self.rng=np.random.default_rng(args.seed+100003*int(os.environ.get('RANK','0'))+index)
        self.episode=0
        self.human_goal_change_count=0
        self.human_goal_sample_failures=0
        self.human_route_arrival_count=0
        self.index=index
        self.timing=dict(reset_s=0.,physics_ipc_s=0.,detector_s=0.,step_s=0.,steps=0,resets=0)
        self.static_rect=torch.as_tensor(self.profile['scene']['rectangles_m'],dtype=torch.float32).reshape(-1,4)
        self.geometry=None

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker=None

    def reset(self,scenario):
        start=time.perf_counter()
        self.close()
        self.episode+=1
        self.scenario=scenario
        self.goal=np.asarray(scenario['robot_goal'],np.float32)
        self.rectangles=scenario.get('rectangles_m',self.profile['scene']['rectangles_m'])
        self.static_rect=torch.as_tensor(self.rectangles,dtype=torch.float32).reshape(-1,4)
        map_filter=self.g.get('detector_map_filter')
        if map_filter is not None:
            from waffle_pi.static_background import simulated_map
            self.detector_static_map=simulated_map(self.cfg.sim.arena_size,self.rectangles,map_filter['resolution_m'])
        else:
            self.detector_static_map=None
        if self.obstacle_policy:
            self.static_route=StaticRoute(self.goal,self.rectangles,self.cfg.sim.arena_size,.49,self.cfg.robot.radius)
        self.episode_gate_steps=0
        self.episode_reward=0.
        self.episode_min_human=self.episode_min_static=math.inf
        self.first_failure=None
        self.radius=np.asarray([h['radius'] for h in scenario['humans']],np.float32)
        self.speed=np.asarray([h['speed'] for h in scenario['humans']],np.float32)
        self.routes=np.asarray([h['waypoints'] for h in scenario['humans']],np.float32)
        self.route=np.zeros(self.n,dtype=np.int64)
        self.dwell_remaining=np.zeros(self.n,dtype=np.int64)
        self.current_human_goals=self.routes[np.arange(self.n),self.route].copy()
        self.policy_tick=0
        self.human_velocity=np.zeros((self.n,2),np.float32)
        self.tracker=Tracker(self.n)
        self.history=TrajectoryHistory(self.n,5)
        self.last_stamp=self.used_stamp=-math.inf
        self.last_sim_time=-math.inf
        self.scan=None
        self.commands=[]
        self.policy_latents=[]
        self.observation_samples=[]
        self.policy_observations=[]
        self.forecasts=[]
        self.episode_terms={}
        self.detection_overflows=0
        self.observation_faults=0
        self.observation_reuses=0
        self.points=None
        self.fault=True
        self.reset_recurrent=True
        self.steps=0
        if self.detector is not None:
            self.detector.reset()
        world,conf=write_case(self.root,self.args.waffle_gazebo_model,self.profile,scenario,int(self.rng.integers(2**31-1)))
        worker_args=(self.args.waffle_gazebo_worker,world,conf,
                        self.root/f'episode_{self.episode:06d}.log',self.args.waffle_gazebo_timeout)
        # Settle on the floor with zero commands. This is not an RL transition.
        warm=round(max(.5,2/self.laser['hz'])/self.g['physics_dt'])
        for attempt in range(2):
            self.worker=self.worker_factory(*worker_args,seed=self.index) if self.worker_factory is Worker else self.worker_factory(*worker_args)
            try:
                self.state=self.worker.step(warm,0.,0.,[[0.,0.]]*self.n,True)
                break
            except RuntimeError as exc:
                message=str(exc)
                retryable='Gazebo worker closed stdout' in message
                self.close()
                event=dict(episode=self.episode,scenario_id=scenario.get('id'),
                           startup_attempt=attempt+1,retryable=retryable,error=message)
                with (self.root/'worker_startup_retries.jsonl').open('a') as f:
                    f.write(json.dumps(event,allow_nan=False)+'\n')
                if not retryable or attempt==1:
                    raise
        if self.state['contact'] or self.state.get('tilt',False) or not self.state['floor_contact_observed']:
            raise RuntimeError('Initial Gazebo contact qualification failed')
        self.ingest(self.state)
        self.truth_robot_trace=[np.asarray(self.state['truth'][:2],dtype=np.float64)]
        self.truth_human_trace=[np.asarray(self.state['humans'],dtype=np.float64).copy()]
        self.truth_time_trace=[float(self.state['time'])]
        self.truth_human_ids=np.asarray([f'person_{i}' for i in range(self.n)])
        if self.scan is None:
            raise RuntimeError('No initial laser observation')
        obs=self.observe()
        self.timing['reset_s']+=time.perf_counter()-start
        self.timing['resets']+=1
        return obs

    def ingest(self,state):
        for key,shape in [('truth',(3,)),('odom',(3,)),('twist',(2,)),('wheels',(2,)),('humans',(self.n,2))]:
            a=np.asarray(state[key])
            if a.shape!=shape or not np.isfinite(a).all():
                raise RuntimeError('Invalid native state '+key)
        sim_time=float(state['time'])
        if not math.isfinite(sim_time) or sim_time<=self.last_sim_time:
            raise RuntimeError('Nonmonotonic Gazebo simulation time')
        self.last_sim_time=sim_time
        for frame in state['scans']:
            stamp=float(frame['stamp'])
            if not math.isfinite(stamp) or stamp<=self.last_stamp:
                raise RuntimeError('Invalid or nonmonotonic simulator scan stamp')
            pose=np.asarray(frame['pose'],dtype=np.float64)
            if pose.shape!=(3,) or not np.isfinite(pose).all():
                raise RuntimeError('Invalid scan pose')
            self.last_stamp=stamp
            values=frame['ranges']
            raw=values.copy() if isinstance(values,np.ndarray) else np.array([float('inf') if x is None else x for x in values],np.float32)
            if len(raw)!=self.laser['rays'] or not math.isclose(frame['min'],self.laser['range_min'],abs_tol=1e-5) or not math.isclose(frame['max'],self.laser['range_max'],abs_tol=1e-5):
                raise RuntimeError('Gazebo scan geometry differs from profile')
            if self.laser['drop_probability']:
                missing=np.nan if self.g.get('sim_no_return_clear') else np.inf
                raw[self.rng.random(len(raw))<self.laser['drop_probability']]=missing
            geometry=ScanGeometry.from_metadata(len(raw),frame['angle_min'],frame['angle_max'],frame['angle_step'])
            if self.geometry is not None and geometry!=self.geometry:
                raise RuntimeError('Unexpected scan geometry change')
            self.geometry=geometry
            if self.detector is None:
                d=self.profile['detector']
                self.detector=self.detector_factory(self.args.waffle_detector_weights,d['model'],
                   self.args.waffle_gazebo_detector_device,d['stride'],d['confidence'],d['max_range'],geometry)
            self.scan=(raw,frame)
            try:
                detector_start=time.perf_counter()
                detection_scan=raw
                filtered=False
                if self.detector_static_map is not None:
                    from waffle_pi.static_background import filter_scan
                    detection_scan=filter_scan(raw,frame,self.laser,self.detector_static_map,
                                               self.g['detector_map_filter']['threshold_m'])
                    filtered=True
                if (filtered or self.g.get('sim_no_return_clear')) and np.isposinf(detection_scan).all():
                    self.detector.reset()
                    points=np.empty((0,2),dtype=np.float32)
                else:
                    points=self.detector.detect(detection_scan,frame['min'],frame['max'])
                self.timing['detector_s']+=time.perf_counter()-detector_start
                x,y,heading=pose
                c,s=math.cos(heading),math.sin(heading)
                sx,sy=self.laser['offset_x'],self.laser['offset_y']
                origin=np.array([x+c*sx-s*sy,y+s*sx+c*sy])
                a=heading+self.laser['yaw']
                ca,sa=math.cos(a),math.sin(a)
                self.points=points@np.array([[ca,sa],[-sa,ca]])+origin
            except ValueError:
                # A bad scan/detection is an observation fault. Runtime errors
                # (including CUDA OOM or a broken model) must abort the run.
                self.points=None
                self.detector.reset()

    def observe(self):
        x,y,theta=self.state['odom']
        xy=np.array([x,y],np.float32)
        valid=np.zeros(self.n,bool)
        rel=np.full((self.n,2),15.,np.float32)
        previous_fault=self.fault
        policy_only=getattr(self.args,'waffle_paper_policy_only',False)
        duplicate=policy_only and self.last_stamp==self.used_stamp
        self.fault=(self.points is None or self.last_stamp<self.used_stamp
                    or (self.last_stamp==self.used_stamp and not policy_only)
                    or self.state['time']-self.last_stamp>.5)
        if not self.fault and duplicate:
            self.observation_reuses+=1
            r=self.tracker.pos-xy
            valid=self.tracker.seen&(np.linalg.norm(r,axis=-1)<=self.cfg.robot.sensor_range)
            rel[valid]=r[valid]
        elif not self.fault:
            if self.last_stamp-self.used_stamp>.5:
                self.tracker=Tracker(self.n)
                self.history.clear()
            self.used_stamp=self.last_stamp
            points=self.points[np.linalg.norm(self.points-xy,axis=-1)<=self.cfg.robot.sensor_range]
            excess_detections=len(points)>self.n and getattr(self.args, 'waffle_paper_policy_only', False)
            if getattr(self.args, 'waffle_paper_policy_only', False):
                from waffle_pi.tracking import nearest_people
                points=nearest_people(points,xy,self.n)
            elif self.obstacle_policy:
                points=points[np.argsort(np.linalg.norm(points-xy,axis=-1),kind='stable')]
            reused=self.tracker.update(points,self.last_stamp,replace_unmatched=getattr(self.args, 'waffle_paper_policy_only', False))
            self.detection_overflows+=int(excess_detections or self.tracker.overflow)
            self.fault=self.tracker.overflow and not self.obstacle_policy
            if not self.fault:
                r=self.tracker.pos-xy
                valid=self.tracker.seen&(np.linalg.norm(r,axis=-1)<=self.cfg.robot.sensor_range)
                rel[valid]=r[valid]
                self.history.append(self.last_stamp,self.tracker.pos,valid,reused)
        if self.fault:
            self.observation_faults+=1
            self.tracker=Tracker(self.n)
            self.history.clear()
            valid[:]=False
            rel[:]=15.
        self.reset_recurrent=previous_fault or self.fault
        if policy_only and getattr(self.args,'waffle_eval_episodes',0):
            stamp_valid=math.isfinite(self.last_stamp)
            self.observation_samples.append((float(self.state['time']),
                float(self.last_stamp) if stamp_valid else 0.,stamp_valid,self.fault,duplicate and not self.fault,int(valid.sum())))
        hist,mask=self.history.sample(self.last_stamp)
        v=self.state['twist'][0]
        obs=dict(robot_node=np.asarray([[x,y,self.cfg.robot.radius,*self.goal,self.cfg.robot.v_pref,theta%(2*math.pi)]],np.float32),
                    temporal_edges=np.asarray([[v*math.cos(theta),v*math.sin(theta)]],np.float32),
                    spatial_edges=np.tile(rel,(1,6)),visible_masks=valid,
                    detected_human_num=np.asarray([max(1,int(valid.sum()))],np.float32),
                    gst_history=hist[0],gst_history_mask=mask[0])
        if self.obstacle_policy:
            raw,f=self.scan
            if self.g.get('sim_no_return_clear'):
                raw=np.where(np.isposinf(raw),f['max'],raw)
            points=scan_points(raw,f['angle_min'],f['angle_step'],f['min'],f['max'],
                               offset=self.laser_offset())
            coverage=(0<=self.state['time']-f['stamp']<=.5 and
                      scan_coverage(raw,f['angle_step'],f['min'],f['max']))
            obs['obstacle_scan']=scan_features(points,f['max'],coverage)
        return obs

    def laser_offset(self):
        return tuple(self.laser[k] for k in ('offset_x','offset_y','yaw'))

    def guard(self,requested):
        if getattr(getattr(self, 'args', None), 'waffle_paper_policy_only', False):
            self.gate_reason='policy_only'
            return requested, False
        raw,f=self.scan
        # A positive infinity from this Gazebo worker is a cast ray with no
        # hit within range. NaNs remain missing and negative infinity remains
        # too close. Keep detector input and the ROS gate behavior unchanged.
        if self.g.get('sim_no_return_clear'):
            raw=np.where(np.isposinf(raw),f['max'],raw)
        v,w=requested
        fresh=(not self.fault and self.points is not None and 0<=self.state['time']-f['stamp']<=.5
               and scan_coverage(raw,f['angle_step'],f['min'],f['max']))
        mv,mw=self.state['twist']
        if self.g.get('obstacle_policy',False):
            scan_fresh=(0<=self.state['time']-f['stamp']<=.5)
            # The request producer fails closed on a perception fault, independently
            # of the raw-scan stopping envelope.
            v_out,w_out=(0.,0.) if self.fault else (v,w)
            cmd,reason=directional_command(v_out,w_out,raw,f['min'],f['max'],
                fresh=scan_fresh,armed=True,estop=False,angle_min=f['angle_min'],
                angle_increment=f['angle_step'],offset=self.laser_offset(),
                measured_speed=mv,measured_angular=mw,**self.cfg.waffle_safety)
            blocked=bool(self.fault or not np.allclose(cmd,requested,atol=1e-7,rtol=0))
            self.gate_reason='person_observation' if self.fault else reason
            return cmd,blocked
        self.gate_reason='legacy_gate'
        cmd=safe_command(v,w,raw,f['min'],f['max'],fresh=fresh,armed=True,estop=False,
                         measured_speed=mv,measured_angular=mw,**self.cfg.waffle_safety)
        blocked=not fresh or (cmd==(0.,0.) and (v!=0. or w!=0.))
        return cmd,blocked

    def next_human_goals(self,positions):
        """Advance hidden crowd goals once per real or lookahead policy tick."""
        pos=np.asarray(positions,dtype=np.float32)
        reached=np.linalg.norm(self.current_human_goals-pos,axis=-1)<.15
        dwell=getattr(self,'waypoint_dwell_ticks',0)
        if dwell:
            remaining=self.dwell_remaining
            arrived=reached & (remaining==0)
            depart=remaining==1
            remaining[remaining>0]-=1
            remaining[arrived]=dwell
            self.human_route_arrival_count+=int(arrived.sum())
            reached=depart
        else:
            self.human_route_arrival_count+=int(reached.sum())
        self.route=(self.route+reached.astype(np.int64))%self.routes.shape[1]
        # An assigned target persists until arrival or another scheduled change.
        self.current_human_goals[reached]=self.routes[np.flatnonzero(reached),self.route[reached]]
        if self.human_dynamics is None:
            return self.current_human_goals
        goals,changed,failed=update_human_goals(pos,self.current_human_goals,self.radius,
            np.asarray(self.state['truth'][:2]),self.goal,self.cfg.robot.radius,
            float(self.profile['scene']['arena_half_extent_m']),self.policy_tick,
            float(self.cfg.env.time_step),self.human_dynamics,self.rng,
            rectangles=getattr(self,'rectangles',self.profile['scene']['rectangles_m']))
        self.current_human_goals=goals.astype(np.float32)
        self.policy_tick+=1
        self.human_goal_change_count+=changed
        self.human_goal_sample_failures+=failed
        return self.current_human_goals

    def _advance_ground_truth_humans(self, future_policy_steps):
        """Continue the simulated crowd after termination to complete paper lookahead."""
        for _ in range(future_policy_steps):
            pos=np.asarray(self.state['humans'],np.float32)
            vel=np.asarray(self.human_velocity,np.float32)
            goal=self.next_human_goals(pos)
            p,v,r,s,g=[torch.as_tensor(x,device=self.device,dtype=torch.float32) for x in
                       (pos[None],vel[None],self.radius[None],self.speed[None],goal[None])]
            preferred=(g-p)/(g-p).norm(dim=-1,keepdim=True).clamp_min(.1)*s[...,None]
            if self.args.waffle_reactive_humans:
                robot=torch.as_tensor([[self.state['truth'][:2]]],device=self.device,dtype=torch.float32)
                twist=self.state['twist'][0]
                theta=self.state['truth'][2]
                rv=torch.as_tensor([[[twist*math.cos(theta),twist*math.sin(theta)]]],device=self.device,dtype=torch.float32)
                human=orca_velocity(torch.cat((p,robot),1),torch.cat((v,rv),1),
                    torch.cat((r,torch.full((1,1),self.cfg.robot.radius,device=self.device)),1),
                    torch.cat((preferred,rv),1),torch.cat((s,torch.full((1,1),.1,device=self.device)),1),
                    dt=self.cfg.env.time_step)[:,:self.n]
            else:
                human=orca_velocity(p,v,r,preferred,s,dt=self.cfg.env.time_step)
            command=human[0].detach().cpu().numpy()
            before=pos.copy()
            for _ in range(self.substeps):
                old=torch.as_tensor(self.state['humans'],dtype=torch.float32)
                proposed=old+torch.as_tensor(command,dtype=torch.float32)*self.gate_dt
                new=constrain_human_step(old,proposed,torch.as_tensor(self.radius),self.cfg.sim.arena_size,self.static_rect)
                hv=((new-old)/self.gate_dt).tolist()
                self.state=self.worker.step(self.physics_iterations,0.,0.,hv,True)
            self.human_velocity=(np.asarray(self.state['humans'],np.float32)-before)/self.cfg.env.time_step
            self.truth_human_trace.append(np.asarray(self.state['humans'],dtype=np.float64).copy())
            self.truth_time_trace.append(float(self.state['time']))

    def _paper_social_metrics(self):
        # T episode transitions need only four extra frames: frame T already
        # follows the final decision, so it supplies that decision's first
        # future point and the earlier T-1 decisions have five-point horizons.
        self._advance_ground_truth_humans(4)
        return intrusion_metrics(self.truth_robot_trace,self.truth_human_trace,self.radius,
                                 self.cfg.robot.radius,future_steps=5)

    def step(self,latent,human_velocity):
        start=time.perf_counter()
        requested=native_twist(latent,self.cfg.waffle_limits,
                               signed=getattr(self.args,'waffle_paper_policy_only',False))
        from waffle_pi.command_transport import transport_twist
        transported=transport_twist(requested,getattr(self.args,'waffle_transport_contract','raw_v1'))
        capture_policy=bool(getattr(self.args,'waffle_paper_policy_only',False) and self.args.waffle_eval_episodes)
        if capture_policy:
            self.policy_latents.append(np.asarray(latent,dtype=np.float64).copy())
        prev=np.asarray(self.state['truth'])
        before=np.linalg.norm(prev[:2]-self.goal)
        old_cost=self.static_route.next(prev[:2])[1] if self.obstacle_policy else before
        clearance=wall=math.inf
        path=turn=0.
        collision=intervened=False
        contact=tilt=human_overlap=wall_overlap=False
        initial_humans=np.asarray(self.state['humans'])
        last_h=initial_humans
        rect=self.static_rect
        for _ in range(self.substeps):
            if collision:
                cmd,blocked=(0.,0.),True
            else:
                cmd,blocked=self.guard(transported)
                intervened|=blocked
            # Human static obstacle rejection supplements contact physics.
            # This does not implement a general obstacle ORCA planner.
            old_h=torch.as_tensor(self.state['humans'],dtype=torch.float32)
            vel=torch.as_tensor(human_velocity,dtype=torch.float32)
            new_h=constrain_human_step(old_h,old_h+vel*self.gate_dt,
                        torch.as_tensor(self.radius),self.cfg.sim.arena_size,rect)
            hv=((new_h-old_h)/self.gate_dt).tolist()
            t0=time.perf_counter()
            # A partial intervention may authorize a turn. The worker's stop
            # bit flushes the motor delay queue and must not erase that turn.
            state=self.worker.step(self.physics_iterations,*cmd,hv,blocked and cmd==(0.,0.))
            if self.obstacle_policy or capture_policy:
                reason='collision' if collision else self.gate_reason
                self.commands.append((state['time'],*requested,*cmd,*state['twist'],
                                      blocked,reason))
            self.timing['physics_ipc_s']+=time.perf_counter()-t0
            self.state=state
            self.ingest(state)
            p=np.asarray(state['truth'])
            h=np.asarray(state['humans'])
            a=last_h-prev[:2]
            b=h-p[:2]
            change=b-a
            t=np.clip(-(a*change).sum(-1)/np.maximum((change*change).sum(-1),1e-10),0.,1.)
            clearance=min(clearance,float(np.min(np.linalg.norm(a+t[:,None]*change,axis=-1)-self.radius-self.cfg.robot.radius)))
            wall=min(wall,float(disk_clearance(torch.as_tensor(p[:2],dtype=torch.float32),self.cfg.robot.radius,
                                self.cfg.sim.arena_size,rect)))
            contact|=bool(state['contact'])
            tilt|=bool(state.get('tilt',False))
            wall_overlap|=wall<=0.
            human_overlap|=clearance<0.
            collision=contact or tilt or wall_overlap or human_overlap
            if collision and self.first_failure is None:
                self.first_failure=dict(time=state['time'],worker_contact=contact,tilt=tilt,
                                        static_overlap=wall_overlap,human_overlap=human_overlap,
                                        contact_entities=state.get('contact_entities',[]))
            path+=state['path'];turn+=state['turn']
            prev,last_h=p,h
        self.steps+=1
        self.human_velocity=(last_h-initial_humans)/self.cfg.env.time_step
        self.truth_robot_trace.append(np.asarray(prev[:2],dtype=np.float64).copy())
        self.truth_human_trace.append(np.asarray(last_h,dtype=np.float64).copy())
        self.truth_time_trace.append(float(self.state['time']))
        dist=float(np.linalg.norm(prev[:2]-self.goal))
        success=dist<self.cfg.robot.radius and not collision
        timeout=self.steps>=round(self.cfg.env.time_limit/self.cfg.env.time_step) and not collision and not success
        outcome=2 if collision else 1 if success else 3 if timeout else 0
        # Episode diagnostics count observations used for actions, not the
        # just-computed next observation (which is unused after termination).
        decision_counts=(self.observation_faults,self.observation_reuses,self.detection_overflows)
        # Capture the actual transition observation before the evaluation-only
        # social-metric lookahead advances the world beyond the episode.
        obs=self.observe() if getattr(self.args,'waffle_paper_policy_only',False) else None
        paper={'paper_itr':float('nan'),'paper_sd_m':float('nan'),'paper_intrusion_steps':0,'paper_episode_steps':0,'paper_sd_sum_m':0.0,'paper_sd_count':0}
        if outcome and self.args.waffle_eval_episodes:
            paper=self._paper_social_metrics()
            if paper['paper_sd_m'] is None:
                paper['paper_sd_m']=float('nan')
        paper_only=getattr(self.args, 'waffle_paper_policy_only', False)
        if paper_only:
            from waffle_pi.paper_objective import progress_reward
            reward=progress_reward(before,dist)
        else:
            reward=3*(before-dist)
        if not paper_only and clearance<self.cfg.reward.discomfort_dist:
            reward=(clearance-self.cfg.reward.discomfort_dist)*self.cfg.reward.discomfort_penalty_factor*self.cfg.env.time_step
        if not paper_only:
            reward-=4.5*turn**2
        if not paper_only and self.profile.get('reward'):
            reward=float(navigation_reward(*[torch.tensor(x) for x in (before,dist,clearance,wall,turn,intervened)],
                                     self.cfg.env.time_step,self.profile['reward']))
        if self.obstacle_policy:
            new_cost=self.static_route.next(prev[:2])[1]
            # Actual route-distance reduction supplies the immediate learning
            # signal. A stationary step has zero progress, including timeouts.
            profile=self.profile['reward']
            dt=self.cfg.env.time_step
            terms=dict(progress=profile['progress']*(min(6.,old_cost)-min(6.,new_cost)),
                       time=-profile['time']*dt,turn=-profile['turn']*turn**2/dt,
                       intervention=-profile['intervention']*intervened*dt,
                       human_clearance=-profile['human_clearance']*max(0.,profile['human_margin']-clearance)*dt,
                       wall_clearance=-profile['wall_clearance']*max(0.,profile['wall_margin']-wall)*dt,
                       terminal={0:0.,1:self.cfg.reward.success_reward,2:self.cfg.reward.collision_penalty,3:0.}[outcome])
            reward=sum(terms.values())
        elif outcome and not (paper_only and outcome==3):
            reward={1:self.cfg.reward.success_reward,2:self.cfg.reward.collision_penalty,3:0.}[outcome]
        metrics=dict(outcome=outcome,**paper,intervened=intervened,last_clearance=clearance,last_static_clearance=wall,
                     last_worker_contact=contact,last_worker_tilt=tilt,last_human_overlap=human_overlap,last_wall_overlap=wall_overlap,
                     last_goal_distance=before,last_goal_distance_after=dist,last_path=path,last_turn=turn,
                     last_observation_fault_frames=decision_counts[0],
                     last_observation_reuse_frames=decision_counts[1],
                     last_detection_overflow_frames=decision_counts[2])
        if self.obstacle_policy:
            self.episode_reward+=reward
            self.episode_gate_steps+=int(intervened)
            self.episode_min_human=min(self.episode_min_human,clearance)
            self.episode_min_static=min(self.episode_min_static,wall)
            for key,value in terms.items():
                self.episode_terms[key]=self.episode_terms.get(key,0.)+value
        if outcome and self.obstacle_policy:
            row=dict(steps=self.steps,reward=self.episode_reward,gate_steps=self.episode_gate_steps,
                     reward_terms=self.episode_terms,first_failure=self.first_failure,
                     min_human_clearance=self.episode_min_human,min_static_clearance=self.episode_min_static,scenario=self.scenario.get('id'),family=self.scenario.get('family','legacy'),
                     detector_overflows=self.detection_overflows,metrics={
                         k:v for k,v in metrics.items() if k not in paper},substeps=self.commands)
            with (self.root/'episode_diagnostics.jsonl').open('a') as stream:
                stream.write(json.dumps(row,allow_nan=False)+'\n')
        if obs is None:
            obs=self.observe()
        self.timing['step_s']+=time.perf_counter()-start
        self.timing['steps']+=1
        return obs,reward,bool(outcome),metrics


class GazeboVecEnv(VecEnv):
    def __init__(self,config,args,device,worker_factory=Worker,detector_factory=DetectorEngine):
        self.cfg,self.args,self.device=config,args,torch.device(device)
        if self.device.type=='cuda' and self.device.index is None:
            self.device=torch.device('cuda',torch.cuda.current_device())
        self.n=args.num_processes
        self.h=config.sim.human_num
        self.rng=np.random.default_rng(args.seed+100003*int(os.environ.get('RANK','0')))
        if args.waffle_gazebo_detector_device=='learner':
            args.waffle_gazebo_detector_device=str(self.device)
        self.profile=config.fidelity
        validate_gazebo_profile(self.profile,args.waffle_require_measured)
        scene_tensors(self.profile,config.sim.arena_size,self.h,config.robot.radius,torch.device('cpu'),
                      args.waffle_scene_split,args.waffle_require_measured)
        self.cases=[s for s in self.profile['scene']['scenarios'] if len(s['humans'])==self.h
                    and s.get('split','train')==args.waffle_scene_split]
        if args.waffle_eval_episodes:
            if args.waffle_eval_episodes>len(self.cases):
                raise ValueError('Evaluation requests more episodes than unique scenarios')
            if args.waffle_require_measured and args.waffle_eval_episodes!=len(self.cases):
                raise ValueError('Evaluation must cover all measured cases')
            ids=[s.get('id') or str(i) for i,s in enumerate(self.cases)]
            if len(set(ids))!=len(ids):
                raise ValueError('Evaluation scenarios must have unique IDs')
        self.order=self.rng.permutation(len(self.cases))
        if args.waffle_eval_episodes and self.profile['gazebo'].get('obstacle_policy'):
            groups={}
            for i in self.order:
                groups.setdefault(self.cases[i]['family'],[]).append(i)
            self.order=np.asarray([group[j] for j in range(max(map(len,groups.values())))
                                   for group in groups.values() if j<len(group)])
        self.cursor=np.arange(self.n)
        self.case_ids=np.zeros(self.n,dtype=np.int64)
        self.eval_quotas=None
        self.eval_completed=np.zeros(self.n,dtype=np.int64)
        self.eval_finished=np.zeros(self.n,dtype=bool)
        self.case_rng=[np.random.default_rng(np.random.SeedSequence([args.seed,int(os.environ.get('RANK','0')),i,971])) for i in range(self.n)]
        root=Path(args.waffle_gazebo_logs)
        root.mkdir(parents=True,exist_ok=True)
        trace_dir=getattr(args,'waffle_eval_trace_dir',None)
        if trace_dir is None and args.waffle_eval_episodes and getattr(args,'waffle_eval_json',None):
            metrics_path=Path(args.waffle_eval_json)
            trace_dir=metrics_path.with_suffix('').with_name(metrics_path.stem+'_traces')
        if trace_dir is None and args.waffle_eval_episodes:
            trace_dir=root/'paper_traces'
        self.eval_trace_dir=Path(trace_dir) if trace_dir else None
        if self.eval_trace_dir is not None:
            if self.eval_trace_dir.exists() and any(self.eval_trace_dir.iterdir()):
                raise FileExistsError(f'evaluation trace directory is not empty: {self.eval_trace_dir}')
            self.eval_trace_dir.mkdir(parents=True,exist_ok=True)
        def file_sha(path):
            p=Path(path) if path else None
            return hashlib.sha256(p.read_bytes()).hexdigest() if p is not None and p.is_file() else ''
        profile_path=getattr(args,'waffle_fidelity_profile',None)
        checkpoint_path=getattr(args,'load_path',None)
        manifest_path=Path(checkpoint_path).resolve().parent.parent/'run_args.json' if checkpoint_path else None
        self.eval_hashes={
            'profile_sha256':file_sha(profile_path),
            'checkpoint_sha256':file_sha(getattr(args,'load_path',None)),
            'checkpoint_manifest_sha256':file_sha(manifest_path),
            'detector_sha256':file_sha(getattr(args,'waffle_detector_weights',None)),
            'model_sdf_sha256':file_sha(getattr(args,'waffle_gazebo_model',None)),
            'worker_sha256':file_sha(getattr(args,'waffle_gazebo_worker',None)),
        }
        self.root=Path(tempfile.mkdtemp(prefix='gazebo-',dir=root))
        self.pool=ThreadPoolExecutor(max_workers=self.n)
        self.reset_pool=ThreadPoolExecutor(max_workers=min(self.n, max(1,int(os.environ.get('WAFFLE_RESET_THREADS',str(self.n))))))
        self.detector_pool=None
        if os.environ.get('WAFFLE_BATCH_DETECTOR','0')=='1' and detector_factory is DetectorEngine:
            from .batched_detector import DetectorPool
            self.detector_pool=DetectorPool(args.waffle_detector_weights,self.profile['detector'],
                args.waffle_gazebo_detector_device,int(os.environ.get('WAFFLE_DETECTOR_BATCH','8')),
                float(os.environ.get('WAFFLE_DETECTOR_WAIT_MS','.5')))
            detector_factory=lambda *a:self.detector_pool.stream(a[-1])
        self.worlds=[PerWorld(config,args,self.device,self.root,i,worker_factory,detector_factory) for i in range(self.n)]
        def box(shape,dtype=np.float32):
            return spaces.Box(-np.inf,np.inf,shape=shape,dtype=dtype)
        obs=spaces.Dict(dict(robot_node=box((1,7)),temporal_edges=box((1,2)),
                      spatial_edges=box((self.h,12)),visible_masks=box((self.h,)),
                      detected_human_num=box((1,))))
        if self.profile['gazebo'].get('obstacle_policy'):
            obs.spaces['obstacle_scan']=box((SECTORS+1,))
            obs.spaces['forecast_valid']=box((self.h,))
        super().__init__(self.n,obs,box((2,)))
        self.actions=None
        self.pinned={}
        self.pinned_enabled=self.device.type=='cuda' and os.environ.get('WAFFLE_PINNED_OBS','0')=='1'

    def _case(self,i):
        if self.args.waffle_eval_episodes:
            ordinal=int(self.cursor[i]//self.n)
            position=int(self.cursor[i])
            if self.eval_quotas is not None:
                if ordinal>=self.eval_quotas[i]:
                    raise RuntimeError('Evaluation lane requested a case after its quota')
                position=int(np.minimum(self.eval_quotas,ordinal).sum()
                             + np.count_nonzero(self.eval_quotas[:i]>ordinal))
            index=int(self.order[position])
            self.cursor[i]+=self.n
        else:
            index=int(self.case_rng[i].integers(len(self.cases)))
        self.case_ids[i]=index
        return self.cases[index]

    def _tensor(self,rows):
        if not self.pinned_enabled:
            return {k:torch.as_tensor(np.stack([r[k] for r in rows]),device=self.device) for k in rows[0]}
        # Reused pinned buffers: wait for prior DMA before overwriting.
        # All copies and consumers use the current CUDA stream.
        out={}
        for k in rows[0]:
            arr=np.stack([r[k] for r in rows])
            if k not in self.pinned:
                host=torch.empty(arr.shape,dtype=torch.from_numpy(arr).dtype,pin_memory=True)
                self.pinned[k]=(host,None)
            host,event=self.pinned[k]
            if event is not None:
                event.synchronize()
            np.copyto(host.numpy(),arr)
            out[k]=host.to(self.device,non_blocking=True)
            event=torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            self.pinned[k]=(host,event)
        return out

    def set_eval_quotas(self,quotas):
        quotas=np.asarray(quotas,dtype=np.int64)
        if quotas.shape!=(self.n,) or (quotas<1).any() or int(quotas.sum())!=int(self.args.waffle_eval_episodes):
            raise ValueError('Evaluation quotas must be positive per lane and sum to requested episodes')
        if self.actions is not None or self.eval_completed.any():
            raise RuntimeError('Evaluation quotas must be set before the first step')
        self.eval_quotas=quotas.copy()
        self.eval_finished[:]=False

    def record_forecasts(self, position, visible, history, history_mask, forecast, mask):
        from waffle_pi.forecast_metrics import constant_velocity
        arrays=[x.detach().cpu().numpy() for x in (
            position,visible,forecast[..., :2],mask[...,0],
            constant_velocity(history,self.cfg.sim.predict_steps),history_mask[:,:, -2:].bool().all(dim=(2,3)))]
        for i,w in enumerate(self.worlds):
            if not self.eval_finished[i]:
                w.forecasts.append(tuple(x[i].copy() for x in arrays))

    def record_policy_observations(self, obs):
        keys=('robot_node','temporal_edges','spatial_edges','visible_masks','detected_human_num')
        arrays=[obs[k].detach().cpu().numpy() for k in keys]
        resets=self.policy_reset.detach().cpu().numpy()
        for i,w in enumerate(self.worlds):
            if not self.eval_finished[i]:
                w.policy_observations.append(tuple(x[i].copy() for x in arrays)+(bool(resets[i]),))

    def _save_eval_trace(self,lane,scenario_index,scenario_id,episode_number,metrics):
        world=self.worlds[lane]
        robot=np.asarray(world.truth_robot_trace,dtype=np.float32)
        humans=np.asarray(world.truth_human_trace,dtype=np.float32)
        times=np.asarray(world.truth_time_trace,dtype=np.float64)
        if len(robot)!=world.steps+1 or len(humans)<len(robot)+4 or len(times)!=len(humans):
            raise RuntimeError('evaluation truth trace is incomplete or lacks the four-frame suffix')
        if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise RuntimeError('evaluation truth timestamps are invalid or nonmonotonic')
        path=self.eval_trace_dir/f'lane-{lane:03d}-episode-{episode_number:04d}-case-{scenario_index:06d}.npz'
        tmp=path.with_name(path.name+'.tmp')
        sd_value=metrics['paper_sd_m']
        sd_valid=sd_value is not None and np.isfinite(sd_value)
        command_trace={}
        if getattr(self.args,'waffle_paper_policy_only',False):
            latents=np.asarray(world.policy_latents,dtype=np.float64)
            commands=np.asarray([row[:-1] for row in world.commands],dtype=np.float64).reshape(-1,8)
            reasons=np.asarray([row[-1] for row in world.commands],dtype=str)
            if (latents.shape!=(world.steps,2) or len(commands)!=world.steps*world.substeps
                    or not np.isfinite(latents).all() or not np.isfinite(commands).all()):
                raise RuntimeError('policy-only action trace is incomplete or invalid')
            observations=np.asarray(world.observation_samples[:world.steps],dtype=np.float64).reshape(-1,6)
            if observations.shape!=(world.steps,6) or len(world.forecasts)!=world.steps:
                raise RuntimeError('policy-only observation trace is incomplete')
            forecast_arrays=[np.stack(items) for items in zip(*world.forecasts)]
            if len(world.policy_observations)!=world.steps:
                raise RuntimeError('policy actor observation trace is incomplete')
            actor_arrays=[np.stack(items) for items in zip(*world.policy_observations)]
            failure=world.first_failure
            command_trace=dict(actor_robot_node=actor_arrays[0],actor_temporal_edges=actor_arrays[1],
                actor_spatial_edges=actor_arrays[2],actor_visible_masks=actor_arrays[3],
                actor_detected_human_num=actor_arrays[4],actor_recurrent_reset=actor_arrays[5],
                observation_samples=observations,
                observation_columns=np.asarray(['decision_time','detection_time','stamp_valid','fault','reused','visible_count']),
                observed_positions=forecast_arrays[0],observed_visible=forecast_arrays[1],
                gst_forecasts=forecast_arrays[2],gst_forecast_valid=forecast_arrays[3],
                cv_forecasts=forecast_arrays[4],cv_forecast_valid=forecast_arrays[5],
                policy_latents=latents,command_samples=commands,command_reasons=reasons,
                command_columns=np.asarray(['time','requested_v','requested_w','sent_v','sent_w',
                                            'measured_v','measured_w','blocked']),
                substeps_per_policy_step=np.asarray(world.substeps,dtype=np.int32),
                action_limits=np.asarray([self.cfg.waffle_limits.max_linear,self.cfg.waffle_limits.max_angular],dtype=np.float64),
                first_failure_valid=np.asarray(failure is not None,dtype=np.bool_),
                first_failure_time=np.asarray(failure['time'] if failure is not None else 0.,dtype=np.float64))
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,
                robot_positions=robot,human_positions=humans,human_radii=np.asarray(world.radius,dtype=np.float32),
                robot_radius=np.asarray(self.cfg.robot.radius,dtype=np.float32),future_steps=np.asarray(5,dtype=np.int32),
                policy_dt=np.asarray(self.cfg.env.time_step,dtype=np.float64),
                robot_times=times[:len(robot)],human_times=times,
                human_ids=world.truth_human_ids,
                episode_steps=np.asarray(world.steps,dtype=np.int32),scenario_index=np.asarray(scenario_index,dtype=np.int32),
                scenario_id=np.asarray(scenario_id),lane=np.asarray(lane,dtype=np.int32),episode_number=np.asarray(episode_number,dtype=np.int32),
                split=np.asarray(self.args.waffle_scene_split),seed=np.asarray(self.args.seed,dtype=np.int64),
                waffle_paper_policy_only=np.asarray(bool(getattr(self.args,'waffle_paper_policy_only',False)),dtype=np.bool_),
                waffle_reward_contract=np.asarray(getattr(self.args,'waffle_reward_contract',None) or ''),
                waffle_tracking_contract=np.asarray(getattr(self.args,'waffle_tracking_contract','')),
                waffle_action_contract=np.asarray(getattr(self.args,'waffle_action_contract','')),
                waffle_attention_contract=np.asarray(getattr(self.args,'waffle_attention_contract','')),
                waffle_observation_contract=np.asarray(getattr(self.args,'waffle_observation_contract','')),
                waffle_transport_contract=np.asarray(getattr(self.args,'waffle_transport_contract','')),
                profile_sha256=np.asarray(self.eval_hashes['profile_sha256']),
                checkpoint_sha256=np.asarray(self.eval_hashes['checkpoint_sha256']),
                checkpoint_manifest_sha256=np.asarray(self.eval_hashes['checkpoint_manifest_sha256']),
                detector_sha256=np.asarray(self.eval_hashes['detector_sha256']),
                model_sdf_sha256=np.asarray(self.eval_hashes['model_sdf_sha256']),
                worker_sha256=np.asarray(self.eval_hashes['worker_sha256']),
                outcome=np.asarray(metrics['outcome'],dtype=np.int32),
                online_itr=np.asarray(metrics['paper_itr'],dtype=np.float64),
                online_sd_valid=np.asarray(sd_valid,dtype=np.bool_),
                online_sd_m=np.asarray(float(sd_value) if sd_valid else 0.,dtype=np.float64),**command_trace)
        os.replace(tmp,path)
        if world.obstacle_policy or getattr(self.args,'waffle_paper_policy_only',False):
            from waffle_pi.forecast_metrics import score_forecasts
            scores=score_forecasts(world.forecasts,humans)
            path.with_suffix('.forecast.json').write_text(json.dumps(scores,allow_nan=False)+'\n')

    def reset(self):
        cases=[self._case(i) for i in range(self.n)]
        rows=list(self.pool.map(lambda x:x[0].reset(x[1]),zip(self.worlds,cases)))
        self.eval_completed[:]=0
        self.eval_finished[:]=False
        self._last_obs=rows
        self._last_metrics=[None]*self.n
        self.policy_reset=torch.ones(self.n,device=self.device,dtype=torch.bool)
        return self._tensor(rows)

    def step_async(self,actions):
        if self.actions is not None:
            raise RuntimeError('Outstanding Gazebo step')
        self.actions=actions.detach().cpu().numpy().copy()

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError('No pending Gazebo step')
        actions,self.actions=self.actions,None
        active=np.ones(self.n,dtype=bool) if self.eval_quotas is None else ~self.eval_finished
        pos=np.stack([w.state['humans'] for w in self.worlds])
        vel=np.stack([w.human_velocity for w in self.worlds])
        radius=np.stack([w.radius for w in self.worlds])
        speed=np.stack([w.speed for w in self.worlds])
        goals=[]
        for i,(w,p) in enumerate(zip(self.worlds,pos)):
            if active[i]:
                goals.append(w.next_human_goals(p))
            else:
                goals.append(w.current_human_goals)
        p,v,r,s,g=[torch.as_tensor(x,device=self.device,dtype=torch.float32) for x in (pos,vel,radius,speed,np.stack(goals))]
        preferred=(g-p)/(g-p).norm(dim=-1,keepdim=True).clamp_min(.1)*s[...,None]
        if self.args.waffle_reactive_humans:
            robot=torch.as_tensor([w.state['truth'][:2] for w in self.worlds],device=self.device,dtype=torch.float32)
            rv=torch.as_tensor([[w.state['twist'][0]*math.cos(w.state['truth'][2]),w.state['twist'][0]*math.sin(w.state['truth'][2])] for w in self.worlds],device=self.device)
            human=orca_velocity(torch.cat((p,robot[:,None]),1),torch.cat((v,rv[:,None]),1),
                       torch.cat((r,torch.full((self.n,1),self.cfg.robot.radius,device=self.device)),1),
                       torch.cat((preferred,rv[:,None]),1),torch.cat((s,torch.full((self.n,1),.1,device=self.device)),1),
                       dt=self.cfg.env.time_step)[:,:self.h]
        else:
            human=orca_velocity(p,v,r,preferred,s,dt=self.cfg.env.time_step)
        old_ids=self.case_ids.copy()
        old_scenario_ids=[self.cases[int(i)].get('id',str(int(i))) for i in old_ids]
        velocities=human.cpu().numpy()
        pending={self.pool.submit(self.worlds[i].step,actions[i],velocities[i]):i for i in range(self.n) if active[i]}
        rows=[None]*self.n
        for i in range(self.n):
            if not active[i]:
                rows[i]=(self._last_obs[i],0.,True,self._last_metrics[i])
        resets={}
        for future in as_completed(pending):
            i=pending[future]
            rows[i]=future.result()
            if rows[i][2]:
                if self.eval_quotas is None:
                    resets[i]=self.reset_pool.submit(self.worlds[i].reset,self._case(i))
                else:
                    self.eval_completed[i]+=1
                    if self.eval_trace_dir is not None:
                        self._save_eval_trace(i,int(old_ids[i]),old_scenario_ids[i],int(self.eval_completed[i]),rows[i][3])
                    if self.eval_completed[i]>=self.eval_quotas[i]:
                        self.eval_finished[i]=True
                    else:
                        resets[i]=self.reset_pool.submit(self.worlds[i].reset,self._case(i))
        obs,rewards,done,metrics=map(list,zip(*rows))
        # Keep the pre-reset timeout state for the reward wrapper. Do not use
        # pinned reusable buffers: the ordinary observation follows immediately.
        timeout=np.asarray([bool(active[i] and done[i] and metrics[i]['outcome']==3) for i in range(self.n)])
        self.timeout_observation = ({k:torch.as_tensor(np.stack([row[k] for row in obs]),device=self.device)
                                     for k in obs[0]}
                                    if getattr(self.args,'waffle_paper_policy_only',False) and timeout.any() else None)
        self.timeout_mask=torch.as_tensor(timeout,device=self.device,dtype=torch.bool)
        self.last_scenario=torch.as_tensor(old_ids,device=self.device)
        self.last_scenario_ids=old_scenario_ids
        for key in metrics[0]:
            setattr(self,key,torch.as_tensor([m[key] for m in metrics],device=self.device))
        for i,future in resets.items():
            obs[i]=future.result()
        self._last_obs=obs
        self._last_metrics=metrics
        self.policy_reset=torch.as_tensor([w.reset_recurrent for w in self.worlds],device=self.device,dtype=torch.bool)
        return self._tensor(obs),torch.as_tensor(rewards,device=self.device,dtype=torch.float32)[:,None],torch.as_tensor(done,device=self.device,dtype=torch.bool),None

    def close(self):
        if self.closed:
            return
        self.closed=True
        self.pool.shutdown(wait=True)
        self.reset_pool.shutdown(wait=True)
        for w in self.worlds:
            w.close()
        if self.detector_pool is not None:
            self.detector_pool.close()
        for _,event in self.pinned.values():
            if event is not None:
                event.synchronize()

    def performance_report(self):
        # Worker times overlap; totals are CPU/world-seconds, not wall time.
        result={k:sum(w.timing[k] for w in self.worlds) for k in self.worlds[0].timing}
        result['human_dynamics']={
            'regime':self.worlds[0].human_dynamics['regime'] if self.worlds[0].human_dynamics else 'legacy_routes',
            'goal_changes':sum(w.human_goal_change_count for w in self.worlds),
            'sample_failures':sum(w.human_goal_sample_failures for w in self.worlds),
            'route_arrivals':sum(w.human_route_arrival_count for w in self.worlds),
            'episodes_started':sum(w.episode for w in self.worlds),
            'per_world':[{'index':w.index,'goal_changes':w.human_goal_change_count,
                          'sample_failures':w.human_goal_sample_failures,
                          'route_arrivals':w.human_route_arrival_count,
                          'episodes_started':w.episode} for w in self.worlds]}
        if self.detector_pool is not None:
            result['detector_pool']=dict(self.detector_pool.stats)
        return result

    def talk2Env_async(self,data):
        pass

    def talk2Env_wait(self):
        return [True]*self.n


def make_gazebo(config,args,device):
    env=GazeboVecEnv(config,args,device)
    try:
        return VecPretextNormalize(env,config=config,ret=False,ob=False,gamma=args.gamma,test=False)
    except BaseException:
        env.close()
        raise
