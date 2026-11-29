#!/usr/bin/env python3
"""Run matched native Gazebo PPO arms until validation qualifies or plateaus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def quality(metrics):
    return (metrics['success_ci95'][0], metrics['collision_ci95'][1],
            metrics['gate_intervention_fraction'])


def passes(metrics):
    success, collision, gate = quality(metrics)
    families = metrics.get('scenario_families', {})
    if families and set(families) != {'legacy'}:
        if set(families) != {'static', 'dynamic', 'mixed'}:
            return False
        if any(r['episodes'] < 20 or r['success_rate'] < .85 or r['collision_rate'] > .05
               or r['p05_min_human_clearance_m'] < .03
               or r['p05_min_wall_clearance_m'] < .03
               or r['mean_paper_itr'] > .10 or r['mean_straight_line_spl'] < .55
               for r in families.values()):
            return False
    return success >= .85 and collision <= .05 and gate <= .30


def improves(metrics, best, margin=.01):
    """Prefer better success; accept safer ties without losing success."""
    success, collision, gate = quality(metrics)
    best_success, best_collision, best_gate = quality(best)
    if success >= best_success + margin:
        return True
    if success < best_success:
        return False
    return (collision <= best_collision - margin or
            (collision <= best_collision and gate <= best_gate - margin))


def stop_reason(streak, stale, checks, *, dry_smoke=False):
    if dry_smoke and checks >= 2:
        return 'smoke_complete'
    if streak >= 3:
        return 'validation_target_reached'
    if not dry_smoke and checks >= 6 and stale >= 4 and streak == 0:
        return 'validation_plateau_target_unmet'
    return None


def evaluate_args(checkpoint, out, split, seed, episodes, worlds):
    if split not in ('validation', 'test'):
        raise ValueError('Campaign evaluation requires a held-out split')
    return ['--load-path', str(checkpoint), '--waffle-scene-split', split,
            '--waffle-eval-episodes', str(episodes), '--seed', str(seed),
            '--num-processes', str(worlds), '--waffle-gazebo-logs', str(out / 'workers'),
            '--waffle-eval-json', str(out / 'metrics.json')]


def invoke(cmd, env, log):
    start = time.monotonic()
    with log.open('x') as stream:
        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - start


def verify_metrics(metrics, split, episodes):
    if (metrics.get('backend') != 'gazebo' or metrics.get('scene_split') != split or
            metrics.get('episodes') != episodes or metrics.get('unique_scenarios') != episodes or
            not metrics.get('paper_trace_offline_verification', {}).get('passed') or
            any(not math.isfinite(x) or not 0 <= x <= 1 for x in quality(metrics))):
        raise ValueError('Invalid or incomplete Gazebo validation result')
    return metrics


def common_args(repo, run_root, profile=None):
    avoidance = profile and json.loads(profile.read_text())['gazebo'].get('obstacle_policy')
    worker = 'waffle_gazebo_worker_avoidance_v1' if avoidance else 'waffle_gazebo_worker_scan_values_20261129'
    assets = {
        '--waffle-fidelity-profile': profile or repo / 'mission/profiles/waffle_gazebo_paper_randomized_500x3.json',
        '--waffle-gazebo-model': run_root / 'upstream/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf',
        '--waffle-gazebo-worker': run_root / 'build' / worker,
        '--waffle-detector-weights': run_root / 'models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth',
    }
    for path in assets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return [sys.executable, str(repo / 'train.py'), '--waffle-pi', '--waffle-native-action',
            '--waffle-gazebo', '--waffle-gazebo-detector-device', 'learner',
            '--waffle-gazebo-timeout', '120', '--waffle-humans', '4', '--gst-adjacent-mask',
            '--num_threads', '1', *[x for key, path in assets.items() for x in (key, str(path))]]


def arm(root, base, env, actor, worlds, args):
    root.mkdir()
    start = time.monotonic()
    best = state = None
    history = []
    stale = streak = 0
    steps = 60
    interval = steps if args.smoke else 4800
    episodes = 1 if args.smoke else 128
    val_worlds = 1 if args.smoke else 8
    while True:
        index = len(history)
        stage = root / f'stage_{index:04d}'
        stage.mkdir()
        out = stage / 'train'
        command = base + [
            '--output_dir', str(out), '--waffle-scene-split', 'train',
            '--waffle-gazebo-logs', str(stage / 'train-workers'),
            '--num-processes', str(worlds), '--num-mini-batch', str(min(2, worlds)),
            '--num-steps', str(steps), '--seq_length', str(steps), '--ppo-epoch', '5',
            '--gamma', '0.995', '--gae-lambda', '0.97',
            '--lr', '0.00004', '--entropy-coef', '0', '--clip-param', '0.2',
            '--num-env-steps', str(interval), '--seed', str(args.seed + 1009 * index),
            '--log-interval', '1', '--save-interval', '10', '--save-training-state']
        if state:
            command += ['--continue-state', str(state)]
        elif args.initialization == 'pretrained':
            command += ['--resume', '--waffle-init-cartesian', '--load-path', str(actor)]
        write_json(stage / 'status.json', {'phase': 'training', 'command': command})
        train_seconds = invoke(command, env, stage / 'training.log')
        summary = json.loads((out / 'training_summary.json').read_text())
        if summary['segment_transitions'] != interval or summary['transitions'] != (index + 1) * interval:
            raise RuntimeError('Unexpected PPO segment transition count')
        state = out / 'training_state.pt'
        checkpoint = out / 'checkpoints' / f"{summary['segment_updates']-1:05d}.pt"
        if not state.is_file() or not checkpoint.is_file():
            raise RuntimeError('Missing durable Gazebo checkpoint')
        validation = stage / 'validation'
        validation.mkdir()
        validation_command = base + evaluate_args(checkpoint, validation, 'validation', args.seed + 100000,
                                                  episodes, val_worlds)
        write_json(stage / 'status.json', {'phase': 'validation', 'command': validation_command})
        eval_seconds = invoke(validation_command, env, validation / 'evaluation.log')
        metrics = verify_metrics(json.loads((validation / 'metrics.json').read_text()), 'validation', episodes)
        perf = json.loads((out / 'gazebo_environment_summary.json').read_text())
        row = dict(index=index, checkpoint=str(checkpoint), summary=summary, quality=quality(metrics),
                   gazebo_worker_totals=perf,
                   success=metrics['success_rate'], collisions=metrics['collision_rate'],
                   gate=metrics['gate_intervention_fraction'], families=metrics.get('scenario_families',{}), train_seconds=train_seconds,
                   validation_seconds=eval_seconds, transitions_per_second=interval/train_seconds,
                   elapsed_s=time.monotonic()-start)
        history.append(row)
        streak = streak + 1 if passes(metrics) else 0
        if best is None or improves(metrics, best):
            best, stale = metrics, 0
        else:
            stale += 1
        reason = stop_reason(streak, stale, len(history), dry_smoke=args.smoke)
        write_json(stage / 'status.json', {'phase': 'complete', **row})
        write_json(root / 'history.json', history)
        print(root.name, row, 'streak', streak, 'stale', stale, flush=True)
        if reason:
            return dict(reason=reason, streak=streak, worlds=worlds, **row)


def select_arms(smoke, arm, cpu_set, gpu_override=None):
    from gazebo_sim.hardware import parse_cpus
    if smoke and arm != 'both':
        raise ValueError('Smoke uses its own single-world setup')
    setups = [('smoke', 1, 1, '32-63')] if smoke else [
        ('candidate16', 16, 0, '0-31'), ('control8', 8, 1, '32-63')]
    if arm != 'both':
        setups = [setup for setup in setups if setup[0] == arm]
    if gpu_override is not None:
        if len(setups) != 1:
            raise ValueError('GPU override requires a single arm')
        name, worlds, gpu, default = setups[0]
        setups = [(name, worlds, gpu_override, '0-31' if gpu_override == 0 else '32-63')]
    if cpu_set is not None:
        if len(setups) != 1:
            raise ValueError('CPU override requires a single arm')
        name, worlds, gpu, default = setups[0]
        chosen = parse_cpus(cpu_set)
        if not chosen <= (parse_cpus(default) & os.sched_getaffinity(0)) or len(chosen) < 2*worlds:
            raise ValueError('CPU override requires two available cores per world')
        setups = [(name, worlds, gpu, cpu_set)]
    return setups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', type=Path, help='Use a separately qualified Gazebo profile')
    parser.add_argument('--seed', type=int, default=449)
    parser.add_argument('--initialization', choices=('pretrained','scratch'), default='pretrained')
    parser.add_argument('--gpu', type=int, choices=(0,1))
    parser.add_argument('--forecast-penalty', type=float, default=.01)
    parser.add_argument('--forecast-mode', choices=('gst','persistence','constant_velocity'), default='gst')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--arm', choices=('both','candidate16','control8'), default='both',
                        help='Run one arm when comparing a new profile against a saved run')
    parser.add_argument('--cpu-set', help='GPU-local CPUs for a single arm')
    parser.add_argument('--freeze-human-attention', action='store_true',
                        help='Freeze the human-human block in both arms')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not __package__:
        sys.path.insert(0,str(repo))
    run_root = args.run_root.resolve(strict=True)
    root = args.output.resolve()
    if not root.is_relative_to(run_root / 'experiments'):
        parser.error('--output must be under the run root experiments directory')
    profile = args.profile.resolve(strict=True) if args.profile else None
    base = common_args(repo, run_root, profile)
    avoidance = profile and json.loads(profile.read_text())['gazebo'].get('obstacle_policy')
    tag = 'avoidance-v1' if avoidance else 'scan-values-20261129'
    if args.forecast_mode != 'gst' and not avoidance:
        parser.error('Forecast ablations require an avoidance profile')
    base += ['--waffle-forecast-mode',args.forecast_mode,
             '--waffle-forecast-penalty',str(args.forecast_penalty)]
    if args.freeze_human_attention:
        base += ['--freeze-human-attention']
    actor = repo / 'trained_models/GST_predictor_rand/checkpoints/41665.pt'
    if not actor.is_file():
        raise FileNotFoundError(actor)
    try:
        setups = select_arms(args.smoke, args.arm, args.cpu_set, args.gpu)
    except ValueError as exc:
        parser.error(str(exc))
    root.mkdir()
    outcomes = {}
    launch = dict(source=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
                  smoke=args.smoke, seed=args.seed, setups=setups,
                  profile=base[base.index('--waffle-fidelity-profile')+1],
                  freeze_human_attention=args.freeze_human_attention,forecast_mode=args.forecast_mode,
                  initialization=args.initialization,forecast_penalty=args.forecast_penalty,
                  quality_target={'success_ci95_lower': .85, 'collision_ci95_upper': .05,
                                  'gate_max': .30, 'consecutive_passes': 3,
                                  'plateau_patience': 4, 'plateau_warmup_checks': 6})
    write_json(root / 'launch.json', launch)
    envs = {}
    os.chdir(repo)
    with ThreadPoolExecutor(max_workers=len(setups)) as pool:
        jobs = {}
        for name, worlds, gpu, cores in setups:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       WAFFLE_RANK_CPUSETS=cores, WAFFLE_WORKER_AFFINITY='1',
                       WAFFLE_WORKER_CORES='2', WAFFLE_RESERVE_CORES='0',
                       WAFFLE_SCAN_TRANSPORT='json', WAFFLE_BATCH_DETECTOR='0',
                       WAFFLE_PINNED_OBS='0',
                       WAFFLE_GAZEBO_PODMAN_IMAGE='localhost/waffle-gazebo-harmonic:'+tag,
                       WAFFLE_GAZEBO_CONTAINER_WORKER='/usr/local/bin/waffle_gazebo_worker',
                       WAFFLE_GAZEBO_RESOURCE_PATH=str(run_root/'upstream/turtlebot3_simulations/turtlebot3_gazebo/models'))
            env['PYTHONPATH'] = os.pathsep.join(map(str, [run_root/'python-deps-np126', repo,
                run_root/'python-deps', run_root/'upstream/2D_lidar_person_detection/dr_spaam']))
            envs[name] = env
            jobs[name] = pool.submit(arm, root / name, base, env, actor, worlds, args)
        for name, job in jobs.items():
            try:
                outcomes[name] = job.result()
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                outcomes[name] = {'reason': 'failed', 'error': str(exc)}
            write_json(root / 'results.json', {'arms': outcomes, 'converged': False})
    result = {'arms': outcomes, 'converged': False}
    qualified = [name for name, item in outcomes.items() if item['reason']=='validation_target_reached']
    if qualified:
        winner = min(qualified, key=lambda name: outcomes[name]['elapsed_s'])
        result['winner'] = winner
        out = root / 'final-test'
        out.mkdir()
        command = base + evaluate_args(Path(outcomes[winner]['checkpoint']), out, 'test', args.seed + 200000, 500, 8)
        write_json(root / 'results.json', result)
        try:
            invoke(command, envs[winner], out / 'evaluation.log')
            test = verify_metrics(json.loads((out / 'metrics.json').read_text()), 'test', 500)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            result['test_error'] = str(exc)
            write_json(root / 'results.json', result)
            return 1
        result['converged'] = passes(test)
        result['test_metrics'] = str(out / 'metrics.json')
    write_json(root / 'results.json', result)
    if any(item['reason']=='failed' for item in outcomes.values()):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
