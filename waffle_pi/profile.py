"""Provisional Waffle Pi simulation configuration."""
from .dynamics import DriveLimits
import json
import math


def _apply_native_simulator_speed_cap(args, arena_flatland, commissioned_speed):
    """Keep hardware commission limits while honoring the SARL sim ceiling."""
    if args.waffle_simulation_speed_override and not (args.waffle_gazebo or arena_flatland):
        raise ValueError("Simulator speed override is restricted to Gazebo or Arena Flatland")
    if not arena_flatland and not args.waffle_simulation_speed_override:
        args.waffle_speed = min(args.waffle_speed, commissioned_speed)
    return args.waffle_speed


def training_speed_provenance(backend):
    """Report simulation limits without presenting them as measured hardware."""
    if backend not in ('gazebo', 'arena_flatland'):
        raise ValueError('Unsupported Waffle training backend')
    return {
        'robot_nominal_hardware_max_speed_mps': .26,
        'robot_onboard_software_safety_cap_mps': .10,
        'robot_hardware_speed_physically_verified': False,
        # Gazebo needs an explicit CLI override; Arena's branch directly
        # retains the requested simulation cap. Both exceed the separate
        # conservative onboard commissioning cap.
        'simulator_speed_override': backend == 'gazebo',
        'simulation_bypasses_onboard_speed_cap': True,
        'robot_speed_cap_provenance': (
            'requested simulator experiment cap; not a hardware commissioning result'),
    }


def configure(config, args):
    if args.env_name != 'CrowdSimPredRealGST-v0' or not args.sort_humans:
        raise ValueError("Waffle profile requires GST and sorted observations")
    config.waffle_pi = True
    from .native import resolve_gst_mask
    native_checkpoint=(args.waffle_native_action and not args.waffle_init_cartesian
                       and (args.waffle_eval_episodes or args.resume))
    args.gst_adjacent_mask=resolve_gst_mask(
        args.gst_adjacent_mask,native=args.waffle_native_action,
        checkpoint=args.load_path if native_checkpoint else None,
        learner_state=args.continue_state)
    if args.waffle_native_action:
        from .native import COMMISSION_V,COMMISSION_W,safety_parameters
        arena_flatland = getattr(args, 'waffle_arena_flatland', False)
        if not (args.waffle_live_orca or args.waffle_replay or args.waffle_gazebo or arena_flatland):
            raise ValueError("Native action training requires a Waffle simulator")
        _apply_native_simulator_speed_cap(args, arena_flatland, COMMISSION_V)
        args.waffle_angular_speed=min(args.waffle_angular_speed,COMMISSION_W)
        config.waffle_safety=safety_parameters(args.waffle_safety_calibration,args.waffle_radius)
    elif args.waffle_init_cartesian or args.waffle_safety_calibration:
        raise ValueError("Native transfer and simulated gate require native action mode")
    if args.waffle_scene_split!='train' and not args.waffle_eval_episodes:
        raise ValueError('Validation/test scenarios may not be used for training')
    if args.waffle_require_measured and args.waffle_eval_episodes and args.waffle_scene_split=='train':
        raise ValueError('Measured evaluation requires a held-out scene split')
    if args.waffle_gazebo and (not args.waffle_fidelity_profile or not args.waffle_detector_weights):
        raise ValueError('Gazebo requires an explicit fidelity profile and detector weights')
    if args.waffle_detector_weights and not args.waffle_fidelity_profile:
        raise ValueError('Neural perception requires fidelity mode')
    if args.waffle_require_measured and not args.waffle_fidelity_profile:
        raise ValueError('Measured fidelity profile required')
    if args.waffle_fidelity_profile:
        from .fidelity import read_profile
        arena_flatland = getattr(args, 'waffle_arena_flatland', False)
        if not (args.waffle_native_action and (args.waffle_live_orca or args.waffle_gazebo or arena_flatland)):
            raise ValueError('Fidelity mode requires native Gazebo or live tensor ORCA')
        if args.waffle_calibration or args.waffle_actuation_delay or args.waffle_compile_dynamics:
            raise ValueError('Fidelity profile owns actuator timing; do not combine with legacy calibration, delay or dynamics compilation')
        if args.waffle_require_measured and not args.waffle_safety_calibration:
            raise ValueError('Separate measured safety record required')
        config.fidelity,args.waffle_fidelity_sha=read_profile(args.waffle_fidelity_profile,args.waffle_require_measured)
        if (not args.waffle_gazebo and not arena_flatland and
                (config.fidelity.get('gazebo',{}).get('obstacle_policy') or
                 any(case.get('rectangles_m') for case in config.fidelity.get('scene',{}).get('scenarios',[])))):
            raise ValueError('Obstacle policy and per-case geometry require native Gazebo')
        if args.waffle_require_measured and not config.fidelity.get('scene'):
            raise ValueError('Measured mode requires explicit surveyed scenarios')
        if args.waffle_require_measured and not args.waffle_gazebo and (not config.fidelity.get('detector_bins') or config.fidelity['detector_bins'][-1]['range_m'][1]<args.waffle_sensor_range):
            raise ValueError('Measured detector bins must cover policy range')
        if args.waffle_sensor_range>config.fidelity['laser']['range_max']:
            raise ValueError('Policy sensor range exceeds physical laser range')
        if args.waffle_detector_weights:
            import hashlib
            from pathlib import Path
            settings=config.fidelity.get('detector')
            if not settings:
                raise ValueError('Neural perception requires detector settings in fidelity profile')
            args.waffle_detector_sha=hashlib.sha256(Path(args.waffle_detector_weights).read_bytes()).hexdigest()
            if settings.get('weights_sha256')!=args.waffle_detector_sha:
                raise ValueError('Detector checkpoint hash mismatch')
            if args.waffle_noise or args.waffle_dropout or args.waffle_detection_delay:
                raise ValueError('Neural detector replaces statistical detector noise/dropout/delay')
            if not args.waffle_gazebo and args.num_processes>16:
                raise ValueError('Neural scan backend initially supports at most 16 independent detector streams')
        if args.waffle_gazebo:
            from gazebo_sim.world import validate_gazebo_profile,source_digest
            from pathlib import Path
            import hashlib
            g=validate_gazebo_profile(config.fidelity,args.waffle_require_measured)
            if (config.fidelity.get('human_dynamics') or {}).get('random_goal_changing'):
                args.waffle_random_goal_contract='persistent_v1'
            if getattr(args, 'waffle_sarl_policy', False):
                # LM-SARL encodes the measured robot/human joint state directly;
                # it does not load the separate GST trajectory predictor.
                args.waffle_gst_identity=None
            else:
                from .checkpoints import gst_checkpoint_identity
                args.waffle_gst_identity=gst_checkpoint_identity(config.pred.model_dir)
            args.waffle_gazebo_model_sha=source_digest(args.waffle_gazebo_model)
            worker=Path(args.waffle_gazebo_worker)
            import os
            if not worker.is_file() or not os.access(worker,os.X_OK) or not math.isfinite(args.waffle_gazebo_timeout) or args.waffle_gazebo_timeout<=0:
                raise ValueError('Build native Gazebo worker and set positive timeout')
            args.waffle_obstacle_policy=g.get('obstacle_policy',False)
            if args.waffle_obstacle_policy:
                args.waffle_reward_contract='route_delta_v2'
            args.waffle_gazebo_worker_sha=hashlib.sha256(worker.read_bytes()).hexdigest()
            image=os.environ.get('WAFFLE_GAZEBO_PODMAN_IMAGE')
            if image:
                from gazebo_sim.hardware import container_worker_identity
                entrypoint=os.environ.get('WAFFLE_GAZEBO_CONTAINER_WORKER','/usr/local/bin/waffle_gazebo_worker')
                image,digest=container_worker_identity(image,entrypoint)
                if digest!=args.waffle_gazebo_worker_sha:
                    raise ValueError('Host and container Gazebo worker binaries differ')
                os.environ['WAFFLE_GAZEBO_PODMAN_IMAGE']=image
                args.waffle_gazebo_image_id=image
                args.waffle_gazebo_container_worker=entrypoint
            if g.get('sim_no_return_clear') and g['worker_sha256']!=args.waffle_gazebo_worker_sha:
                raise ValueError('Worker differs from the qualified no-return scan protocol')
            if args.waffle_safety_calibration:
                args.waffle_safety_sha=hashlib.sha256(Path(args.waffle_safety_calibration).read_bytes()).hexdigest()
            if args.waffle_require_measured and g.get('safety_sha256')!=args.waffle_safety_sha:
                raise ValueError('Safety calibration hash differs from measured profile')
            if args.waffle_require_measured and (g['model_sha256']!=args.waffle_gazebo_model_sha or g['worker_sha256']!=args.waffle_gazebo_worker_sha):
                raise ValueError('Measured Gazebo model or worker hash mismatch')
            if args.waffle_dynamics_randomization or args.waffle_pose_drift or args.waffle_occlusion:
                raise ValueError('Gazebo owns physics and occlusion; put measured variations in its profile, not tensor flags')
            if args.waffle_require_measured and os.environ.get('WAFFLE_BATCH_DETECTOR','0')=='1':
                raise ValueError('Measured reference requires unbatched detector; qualify batch parity separately')
            if args.waffle_require_measured and (args.amp_bf16 or args.tf32 or args.compile_policy or args.compile_gst or args.cuda_graph_actor or args.cuda_graph_gst or args.cuda_graph_ppo):
                raise ValueError('Measured reference uses eager FP32; accelerated experiments require separate parity qualification')
        if config.fidelity.get('reward'):
            from .quality import validate_reward
            validate_reward(config.fidelity['reward'])
        laser=config.fidelity['laser']
        if math.hypot(laser['offset_x'],laser['offset_y'])>config.waffle_safety['sensor_offset']+1e-6:
            raise ValueError('Safety sensor offset must cover measured extrinsics')
    if args.waffle_calibration:
        with open(args.waffle_calibration) as handle:
            calibration=json.load(handle)
        if calibration.get('schema')!='waffle_motor_fit_v1':
            raise ValueError("Expected offline motor fit JSON")
        args.waffle_motor_tau=float(calibration['motor_tau'])
        args.waffle_wheel_accel=float(calibration['wheel_accel'])
        delay=float(calibration['command_delay_s'])
        if not math.isfinite(delay) or not 0<=delay<=.5:
            raise ValueError("Invalid fitted command delay")
        args.waffle_actuation_delay=int(round(delay/.25))
    if not 0<=args.waffle_actuation_delay<=8 or not 0<=args.waffle_dynamics_randomization<=.5:
        raise ValueError("Invalid command delay or dynamics randomization")
    if (args.waffle_actuation_delay or args.waffle_dynamics_randomization) and not (args.waffle_live_orca or args.waffle_replay):
        raise ValueError("Actuation delay and dynamics randomization require tensor simulator")
    config.waffle_limits = DriveLimits(max_linear=args.waffle_speed,
        max_angular=args.waffle_angular_speed,
        max_wheel=0.26/0.033 if args.waffle_native_action else args.waffle_speed/0.033, motor_tau=args.waffle_motor_tau,
        wheel_accel=args.waffle_wheel_accel)
    config.action_space.kinematics = 'unicycle'
    config.robot.v_pref = args.waffle_speed
    config.robot.radius = args.waffle_radius
    config.robot.sensor_range = args.waffle_sensor_range
    config.robot.visible = False
    config.sim.arena_size = args.waffle_arena
    config.sim.circle_radius = args.waffle_arena
    config.sim.human_num = args.waffle_humans
    config.sim.human_num_range = 0
    config.env.time_limit = args.waffle_timeout
    config.sim2real.use_dummy_detect = False
    config.waffle_min_goal = 1.5
    config.waffle_max_goal = min(4., 2*(args.waffle_arena-args.waffle_radius))
    if (not 0 < args.waffle_radius or not 1 <= args.waffle_humans <= 20
            or not 0 < args.waffle_sensor_range <= 5
            or config.waffle_max_goal <= 1.5
            or args.waffle_timeout <= config.waffle_max_goal/args.waffle_speed):
        raise ValueError("Invalid Waffle profile or infeasible episode")
