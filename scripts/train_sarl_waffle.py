#!/usr/bin/env python3
"""Train the original SARL value method with Gazebo or Arena Flatland."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Load the Waffle configuration without importing the incompatible, similarly
# named CrowdNav++ package. The authors use that package name for SARL too.
spec = importlib.util.spec_from_file_location("waffle_config", ROOT / "crowd_nav/configs/config.py")
waffle_config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(waffle_config)
sys.path.insert(0, str(ROOT / "third_party/sarl"))

import configparser
import numpy as np
import torch
from arguments import get_args
from crowd_nav.utils.explorer import Explorer
from crowd_nav.utils.memory import ReplayMemory
from crowd_nav.utils.trainer import Trainer
from waffle_pi.profile import training_speed_provenance
from crowd_sim.envs.utils.info import ReachGoal, Collision, Timeout
from sarl_waffle.expert import WaffleORCA
from sarl_waffle.flatland_expert import FlatlandScriptedCrowdExpert
from sarl_waffle.arena_flatland_env import ARENA_PHYSICS_STEP_S, PaperArenaFlatland
from sarl_waffle.policy import WaffleSARL
from sarl_waffle.scenarios import PaperScenarios
from sarl_waffle.checkpoint import (capture as capture_checkpoint, restore as restore_checkpoint,
                                   file_digests, tree_files, SCHEMA)
from sarl_waffle.training_schedule import (MAX_RL_EPISODES, EPSILON_DECAY_EPISODES, VALIDATION_INTERVAL_EPISODES,
    VALIDATION_EPISODES, VALIDATION_TARGET_STREAK, rl_training_stop_reason)

HELDOUT_EVALUATION_PROTOCOL = "sarl_two_disjoint_500_case_test_banks_v2"


@contextmanager
def run_directory_lock(output):
    """Prevent concurrent trainers from mutating one run's durable state."""
    lock_path = Path(output) / ".sarl_training.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another SARL trainer already owns output directory: %s" % output) from exc
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


class RobotProxy:
    """Present the measured state to the upstream SARL Explorer."""
    def __init__(self, time_step, v_pref):
        self.time_step = time_step
        self.v_pref = v_pref
        self.policy = None

    def set_policy(self, policy):
        self.policy = policy

    def act(self, state):
        return self.policy.predict(state)


def probe_terminal_outcome(info, done):
    """Return a stable manifest label for a probe's last SARL transition."""
    if isinstance(info, Collision):
        return "collision"
    if isinstance(info, ReachGoal):
        return "reach_goal"
    if isinstance(info, Timeout):
        return "timeout"
    if done:
        return type(info).__name__
    return "not_terminal"


def environment(run_root, output, seed, device, episode_limit=120, human_speed=1.,
                time_step=.5, disable_gate=False, backend="arena_flatland", room_area_m2=5.):
    profile = ROOT / "mission/profiles/waffle_gazebo_avoidance_500x3.json"
    detector = run_root / "models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth"
    argv = ["--waffle-pi", "--waffle-sarl-policy", "--waffle-native-action",
            "--waffle-humans", "5", "--waffle-arena", "5", "--waffle-timeout", "120",
            "--waffle-speed", ".2", "--num-processes", "1", "--seed", str(seed),
            "--waffle-fidelity-profile", str(profile), "--waffle-detector-weights", str(detector),
            "--waffle-gazebo-detector-device", str(device), "--waffle-gazebo-logs", str(output / "workers")]
    if backend == "gazebo":
        from sarl_waffle.gazebo_env import PaperGazebo
        from gazebo_sim.world import source_digest
        import hashlib

        model = ROOT / "gazebo_sim/models/turtlebot3_waffle_pi/model.sdf"
        worker = run_root / "build/waffle_gazebo_worker_avoidance_v1"
        model_root = model.parent.parent
        required = ("turtlebot3_waffle_pi/model.sdf",
                    "turtlebot3_common/meshes/bases/waffle_pi_base.stl",
                    "turtlebot3_common/meshes/sensors/lds.stl",
                    "turtlebot3_common/meshes/wheels/left_tire.stl",
                    "turtlebot3_common/meshes/wheels/right_tire.stl")
        if not os.environ.get("WAFFLE_GAZEBO_RESOURCE_PATH") or not model.is_file() \
                or not model_root.is_dir() or any(not (model_root / item).is_file() for item in required):
            raise FileNotFoundError("pinned official Waffle Pi Harmonic model or mesh resources are missing")
        # The source profile belongs to an earlier qualification run and its
        # hashes do not identify today's pinned SDF/worker.  Derive a per-run
        # profile that binds the unchanged simulator settings to these exact
        # inputs, so the no-return contract remains enabled and auditable.
        profile_data = json.loads(profile.read_text())
        profile_data["gazebo"]["model_sha256"] = source_digest(model)
        profile_data["gazebo"]["worker_sha256"] = hashlib.sha256(worker.read_bytes()).hexdigest()
        profile = output / "effective_fidelity_profile.json"
        profile.write_text(json.dumps(profile_data, indent=2, sort_keys=True) + "\n")
        argv[argv.index("--waffle-fidelity-profile") + 1] = str(profile)
        argv.extend(["--waffle-gazebo", "--waffle-simulation-speed-override",
                     "--waffle-gazebo-model", str(model),
                     "--waffle-gazebo-worker", str(worker)])
        # Match the Gazebo worker's validated angular command envelope.
        argv.extend(["--waffle-angular-speed", ".5"])
    elif backend == "arena_flatland":
        # Both the preferred speed and the SARL action-space ceiling are 0.2
        # m/s. The upstream model's 0.26 m/s value is a hardware capability,
        # not the requested training command limit.
        argv.extend(["--waffle-arena-flatland", "--waffle-speed", ".2",
                     "--waffle-angular-speed", "1.82", "--waffle-radius", ".208",
                     "--waffle-sensor-range", "3.5"])
    else:
        raise ValueError("unsupported simulator backend: " + str(backend))
    args = get_args(argv)
    cfg = waffle_config.Config(args)
    # Retain the open-room profile defaults. Static-block cases are attached
    # deterministically by PaperScenarios and passed as physical geometry to
    # each backend; do not enable the separate PPO obstacle-route reward.
    if room_area_m2 not in (5., 10., 15.):
        raise ValueError("room_area_m2 must be one of 5, 10, or 15")
    cfg.fidelity["scene"]["arena_half_extent_m"] = room_area_m2 ** 0.5 / 2.0
    # Static-block cases are generated by PaperScenarios and passed unchanged
    # to both simulator backends. Keep the profile's nominal open-room default.
    cfg.fidelity.pop("human_dynamics", None)
    cfg.fidelity["gazebo"]["obstacle_policy"] = False
    cfg.fidelity["gazebo"]["pedestrian_waypoint_dwell_s"] = 0
    cfg.humans.radius = .3
    cfg.robot.v_pref = .2
    cfg.env.time_step = float(time_step)
    cfg.env.time_limit = episode_limit
    cfg.humans.v_pref = float(human_speed)
    if backend == "arena_flatland":
        cfg.robot.v_pref = .2
        cfg.robot.radius = .208
        cfg.robot.sensor_range = 3.5
        # Arena's Waffle Pi publishes a 3.5 m scan; the older Gazebo profile
        # limited DR-SPAAM to 3.0 m, which can discard valid Arena detections.
        cfg.fidelity["detector"]["max_range"] = 3.5
    robot = RobotProxy(cfg.env.time_step, cfg.robot.v_pref)
    scenarios = PaperScenarios(cfg.robot.radius, cfg.robot.v_pref, cfg.humans.v_pref,
                               cfg.env.time_limit, cfg.env.time_step, seed=seed,
                               room_area_m2=room_area_m2)
    if backend == "gazebo":
        env = PaperGazebo(cfg, args, device, output / "workers", scenarios, robot)
    else:
        env = PaperArenaFlatland(cfg, args, device, output / "workers", scenarios, robot)
    if disable_gate and backend == "gazebo":
        # Simulator experiment only; never applied to robot command nodes.
        env.world.guard = lambda requested: (requested, False)
    return env, robot, cfg


def policy_for(cfg, device):
    config = configparser.RawConfigParser()
    config.read(ROOT / "third_party/sarl/crowd_nav/configs/policy.config")
    config.set("action_space", "kinematics", "unicycle")
    # LM-SARL is the full paper model with the human-human occupancy map.
    config.set("sarl", "with_om", "true")
    # Five detector tracks plus one nearest scan-derived obstacle proxy per
    # sector. The model's weights still consume the original 13-D SARL node;
    # the larger actor set adds no simulator-truth feature or weight shape.
    policy = WaffleSARL(cfg.waffle_limits.max_linear,cfg.waffle_limits.max_angular,
                        cfg.env.time_step, max_humans=5 + 36)
    policy.configure(config)
    policy.set_device(device)
    return policy


def evaluate(env, robot, policy, episodes, phase="val", first_case=None):
    if phase not in ("val", "test") or episodes <= 0:
        raise ValueError("evaluation requires val/test phase and a positive episode count")
    if first_case is not None and (phase != "test" or first_case < 0):
        raise ValueError("explicit evaluation case ranges are supported only for nonnegative test cases")
    policy.set_phase(phase)
    robot.set_policy(policy)
    success = collision = 0
    scenario_ids = []
    scenario_seeds = []
    scenario_families = []
    episode_records = []
    for index in range(episodes):
        case_index = None if first_case is None else first_case + index
        state = env.reset(phase) if case_index is None else env.reset(phase, case_index=case_index)
        done = False
        decision_steps = 0
        executed_actions = 0
        case_id = getattr(env.scenarios, "last_case_id", None)
        if case_id is not None:
            scenario_ids.append(case_id)
        case_seed = getattr(env.scenarios, "last_case_seed", None)
        if case_seed is not None:
            scenario_seeds.append(int(case_seed))
        case_family = getattr(env.scenarios, "last_case_family", None)
        if case_family is not None:
            scenario_families.append(case_family)
        while not done:
            state, _, done, info = env.step(robot.act(state))
            decision_steps += 1
            executed_actions += bool(getattr(info, "action_executed", True))
        if isinstance(info, ReachGoal):
            outcome = "ReachGoal"
            success += 1
        elif isinstance(info, Collision):
            outcome = "Collision"
            collision += 1
        elif isinstance(info, Timeout):
            outcome = "Timeout"
        else:
            raise RuntimeError("evaluation ended with an unrecognized terminal outcome: %r" % (info,))
        own = state.self_state
        episode_records.append({
            "episode_index": index,
            "scenario_id": case_id,
            "scenario_generation_seed": None if case_seed is None else int(case_seed),
            "scenario_family": case_family,
            "outcome": outcome,
            "decision_steps": decision_steps,
            "executed_actions": executed_actions,
            "simulated_duration_s": float(env.global_time),
            "final_goal_error_m": float(np.hypot(own.gx - own.px, own.gy - own.py)),
        })
    if scenario_ids and (len(scenario_ids) != episodes or len(set(scenario_ids)) != episodes):
        raise RuntimeError("evaluation phase repeated a scenario ID within one evaluation pass")
    if scenario_seeds and (len(scenario_seeds) != episodes or len(set(scenario_seeds)) != episodes):
        raise RuntimeError("evaluation repeated a deterministic scenario-generation seed")
    if phase == "test":
        if (len(scenario_ids) != episodes or len(scenario_seeds) != episodes
                or len(scenario_families) != episodes):
            raise RuntimeError("held-out evaluation is missing per-case ID, seed, or family metadata")
        if any(family not in ("circle_crossing", "static_block")
               for family in scenario_families):
            raise RuntimeError("held-out evaluation contains an unknown scenario family")
        if first_case is not None:
            expected_ids = ["paper-test-%d" % case for case in
                            range(first_case, first_case + episodes)]
            if scenario_ids != expected_ids:
                raise RuntimeError("held-out evaluation did not preserve its requested case range")
    return {"phase": phase, "episodes": episodes, "successes": success, "collisions": collision,
            "timeouts": episodes - success - collision,
            "success_rate": success/episodes, "collision_rate": collision/episodes,
            "scenario_ids": scenario_ids, "scenario_generation_seeds": scenario_seeds,
            "scenario_families": scenario_families,
            "scenario_family_counts": {name: scenario_families.count(name)
                                        for name in sorted(set(scenario_families))},
            "episode_records": episode_records}


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    with tmp.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def reconcile_training_outcomes(path, stage, completed_episodes):
    """Drop log rows from episodes rolled back to the last durable checkpoint."""
    path = Path(path)
    if not path.exists():
        return
    if stage not in ("imitation_data", "reinforcement_learning") or completed_episodes < 0:
        raise ValueError("invalid checkpoint boundary for training log reconciliation")
    rows = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_stage, episode = row.get("stage"), row.get("episode")
        if row_stage not in ("imitation", "reinforcement_learning") or not isinstance(episode, int) or episode < 1:
            raise ValueError("training outcome log contains an invalid row")
        key = (row_stage, episode)
        if key in rows and rows[key] != row:
            raise ValueError("training outcome log contains conflicting duplicate episodes")
        rows[key] = row
    retained = []
    for (row_stage, episode), row in rows.items():
        if row_stage == "imitation":
            keep = stage == "reinforcement_learning" or episode <= completed_episodes
        else:
            keep = stage == "reinforcement_learning" and episode <= completed_episodes
        if keep:
            retained.append(row)
    retained.sort(key=lambda row: (0 if row["stage"] == "imitation" else 1, row["episode"]))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in retained:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def append_training_outcome(path, row):
    path = Path(path)
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_validation_record(path, record):
    """Atomically write one record per validation episode, rejecting conflicts."""
    path = Path(path)
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            episode = existing.get("episode")
            if episode is None:
                raise ValueError("validation log row has no episode index")
            if episode in records and records[episode] != existing:
                raise ValueError("validation log contains conflicting duplicate episode")
            records[episode] = existing
    episode = record.get("episode")
    if episode is None:
        raise ValueError("validation record has no episode index")
    if episode in records and records[episode] != record:
        raise ValueError("validation episode already has a different result")
    records[episode] = record
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for index in sorted(records):
            stream.write(json.dumps(records[index], sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def reconcile_validation_records(path, checkpoint_episode, checkpoint_record):
    """Make validation history agree with the durable recovery boundary."""
    if (type(checkpoint_episode) is not int or checkpoint_episode < -1
            or ((checkpoint_episode == -1) != (checkpoint_record is None))
            or (checkpoint_record is not None
                and (not isinstance(checkpoint_record, dict)
                     or checkpoint_record.get("episode") != checkpoint_episode))):
        raise ValueError("invalid checkpoint validation boundary")
    path = Path(path)
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            existing = json.loads(line)
            episode = existing.get("episode")
            if type(episode) is not int or episode < 0:
                raise ValueError("validation log row has an invalid episode index")
            if episode > checkpoint_episode:
                continue
            if episode in records and records[episode] != existing:
                raise ValueError("validation log contains conflicting duplicate episode")
            records[episode] = existing
    if checkpoint_record is not None:
        episode = checkpoint_episode
        if episode in records and records[episode] != checkpoint_record:
            raise ValueError("checkpoint validation record conflicts with durable log")
        records[episode] = checkpoint_record
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for episode in sorted(records):
            stream.write(json.dumps(records[episode], sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def write_json_atomic(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def canonical_digest(value):
    """Hash a JSON-compatible run identity with stable key ordering."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=457)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--episode-limit", type=int, default=120)
    parser.add_argument("--room-area-m2", type=float, choices=(5., 10., 15.), default=5.)
    parser.add_argument("--human-speed", type=float, default=1.0,
                        help="ORCA pedestrians' preferred speed in m/s")
    parser.add_argument("--time-step", type=float, default=.5,
                        help="policy/control interval in seconds; Arena keeps 0.01 s physics substeps")
    parser.add_argument("--backend", choices=("arena_flatland", "gazebo"), default="arena_flatland",
                        help="training simulator (Arena Flatland is the default; Gazebo remains available)")
    parser.add_argument("--disable-gate", action="store_true", help="disable simulated gate for comparison")
    parser.add_argument("--resume", action="store_true", help="resume this output directory from its recovery checkpoint")
    args=parser.parse_args()
    if args.episode_limit < 2:
        raise ValueError("episode limit must be at least two seconds")
    if args.human_speed <= 0 or args.time_step <= 0:
        raise ValueError("human speed and time step must be positive")
    root=args.run_root.resolve(strict=True)
    output=args.output.resolve()
    experiment_root = root / "experiments"
    if output != experiment_root and experiment_root not in output.parents:
        raise ValueError("output must be inside the mission experiments directory")
    if args.resume:
        if args.probe_steps or not (output / "recovery.pt").is_file():
            raise ValueError("resume requires an existing recovery.pt and cannot use probe mode")
    else:
        output.mkdir(parents=True,exist_ok=False)
    with run_directory_lock(output):
        return _run_training(args, root, output)


def _run_training(args, root, output):
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is not available")
    # Configure the selected backend before checkpoint identity is computed:
    # the Gazebo profile resolves and verifies the immutable worker image ID.
    env,robot,cfg=environment(root,output,args.seed,device,args.episode_limit,
                              args.human_speed,args.time_step,args.disable_gate,args.backend,args.room_area_m2)
    manifest={"method":"LM-SARL", "paper":"arxiv:1809.08835", "seed":args.seed,
              "device":str(device),
              "upstream_commit":"20d678085c06831e658a65b9e20c8bb6f6ecdc10",
              "optimizer":"Adam (paper; upstream release uses SGD)",
              "imitation_episodes":3000,"imitation_epochs":50,"imitation_lr":.01,
              "rl_episodes_max":MAX_RL_EPISODES,
              "rl_lr":.001,"batch_size":100,"rl_batches":100,"gamma":.9,
              "epsilon_start":.5,"epsilon_end":.1,"epsilon_decay_episodes":EPSILON_DECAY_EPISODES,
              "time_step":args.time_step,"episode_limit_s":args.episode_limit,
              "human_preferred_speed_mps":args.human_speed,
              "human_count":5,"human_radius_m":.3,
              "robot_speed_mps":.2,"robot_command_limit_mps":.2,
              # These provenance fields distinguish simulated limits from
              # the separate, uncommissioned onboard safety cap.
              **training_speed_provenance(args.backend),
              "robot_yaw_limit_radps":1.82 if args.backend == "arena_flatland" else .5,
              "simulator_backend":args.backend, "room_area_m2":args.room_area_m2,
              "training_image_id":os.environ.get("SARL_TRAINING_IMAGE_ID"),
              "gazebo_worker_image_id":os.environ.get("WAFFLE_GAZEBO_PODMAN_IMAGE"),
              "room_side_length_m":args.room_area_m2 ** .5,
              "circle_crossing_goal_distance_m":args.room_area_m2 ** .5 - 2. * max(
                  .3, .208 if args.backend == "arena_flatland" else .25) - .08,
              "robot_radius_m":.208 if args.backend == "arena_flatland" else .25,
              "arena_physics_step_s":ARENA_PHYSICS_STEP_S if args.backend == "arena_flatland" else None,
              "policy_action_interval_s":args.time_step,
              "human_motion_model":"Arena Flatland Tween2 scripted routes" if args.backend == "arena_flatland" else "Gazebo ORCA",
              "episode_limit_reason":"explicit cross-product episode limit; termination is evaluated in simulated seconds",
              "safety_gate":("not implemented by arena_flatland" if args.backend == "arena_flatland"
                             else "disabled in simulator" if args.disable_gate else "enabled"),
              "observation":"odom, DR-SPAAM tracks, and 36-sector scan-derived static proxies",
              "lookahead":"swept ideal-unicycle clearance over policy interval; observed actors use constant velocity and static scan proxies remain stationary",
              "lookahead_sample_dt_s":(ARENA_PHYSICS_STEP_S if args.backend == "arena_flatland"
                                       else cfg.fidelity["gazebo"].get("gate_dt", .05)),
              "action":"differential drive",
              "scenarios":"five circle-crossing humans; 3/4 standard cases and 1/4 deterministic central static-block cases; compact-room angular noise disabled",
              "heldout_test_bank_count":2,"heldout_test_episodes_per_bank":500,
              "heldout_test_episodes":1000,
              "heldout_test_protocol":HELDOUT_EVALUATION_PROTOCOL,
              "probe_steps":args.probe_steps,
              "probe_steps_requested":args.probe_steps,
              "probe_steps_completed":None,
              "probe_simulated_duration_s":None,
              "probe_terminal_outcome":"not_run",
              "status":"starting"}
    config_identity = {"seed": args.seed, "backend": args.backend, "device":str(device),
                       "episode_limit": args.episode_limit,
                       "room_area_m2": args.room_area_m2, "human_count": 5,
                       "human_radius_m": .3, "human_speed": args.human_speed,
                       "robot_speed_mps": .2, "robot_command_limit_mps": .2,
                       **training_speed_provenance(args.backend),
                       "robot_radius_m": cfg.robot.radius,
                       "static_obstacle_observation":"nearest non-person scan return per 36 sectors; 3cm proxy expanded by robot footprint",
                       "static_obstacle_case_frequency":"one in four, alternating rectangle orientation",
                       "policy_max_observed_actors":41,
                       "robot_angular_limit_radps": cfg.waffle_limits.max_angular,
                       "time_step": args.time_step,
                       "heldout_test_protocol": HELDOUT_EVALUATION_PROTOCOL,
                       "disable_gate": args.disable_gate,
                       "training_image_id": os.environ.get("SARL_TRAINING_IMAGE_ID")}
    config_identity["training_schedule"] = {
        "imitation_episodes": manifest["imitation_episodes"],
        "imitation_epochs": manifest["imitation_epochs"],
        "imitation_learning_rate": manifest["imitation_lr"],
        "reinforcement_learning_rate": manifest["rl_lr"],
        "batch_size": manifest["batch_size"],
        "rl_batches_per_episode": manifest["rl_batches"],
        "gamma": manifest["gamma"],
        "epsilon_start": manifest["epsilon_start"],
        "epsilon_end": manifest["epsilon_end"],
        "epsilon_decay_episodes": manifest["epsilon_decay_episodes"],
        "target_update_episodes": 50,
        "max_rl_episodes": manifest["rl_episodes_max"],
        "checkpoint_interval_imitation_episodes": 50,
        "checkpoint_interval_rl_episodes": VALIDATION_INTERVAL_EPISODES,
        "validation_interval_episodes": VALIDATION_INTERVAL_EPISODES,
        "validation_episodes": VALIDATION_EPISODES,
        "validation_success_rate_min": .9,
        "validation_collision_rate_max": .05,
        "validation_streak_required": VALIDATION_TARGET_STREAK,
        "heldout_test_bank_count": 2,
        "heldout_test_episodes_per_bank": 500,
        "heldout_test_episodes": 1000,
    }
    if args.backend == "gazebo":
        config_identity["gazebo_worker_image_id"] = os.environ.get("WAFFLE_GAZEBO_PODMAN_IMAGE")
    identity_files = {"detector_weights": root / "models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth",
                      "profile": Path(getattr(args, "waffle_fidelity_profile", None) or
                                      ROOT / "mission/profiles/waffle_gazebo_avoidance_500x3.json")}
    # Include all Python sources in the policy/adapter and pinned SARL code so
    # recovery refuses to mix changed observation or learning implementations.
    for directory in (ROOT / 'sarl_waffle', ROOT / 'waffle_pi', ROOT / 'third_party/sarl/crowd_nav',
                      ROOT / 'third_party/sarl/crowd_sim'):
        for source in directory.rglob('*.py'):
            identity_files[str(source.relative_to(ROOT))] = source
    identity_files['trainer'] = Path(__file__).resolve()
    identity_files['arguments'] = ROOT / 'arguments.py'
    identity_files['waffle_config'] = ROOT / 'crowd_nav/configs/config.py'
    for source in (ROOT / 'third_party/sarl/crowd_nav/configs').glob('*.config'):
        identity_files[str(source.relative_to(ROOT))] = source
    if args.backend == 'gazebo':
        identity_files['gazebo_worker'] = root / 'build/waffle_gazebo_worker_avoidance_v1'
        identity_files['gazebo_model'] = ROOT / 'gazebo_sim/models/turtlebot3_waffle_pi/model.sdf'
        for source in (ROOT / 'gazebo_sim/models/turtlebot3_common').rglob('*.stl'):
            identity_files[str(source.relative_to(ROOT))] = source
        for source in (ROOT / 'gazebo_sim').rglob('*.py'):
            identity_files[str(source.relative_to(ROOT))] = source
    else:
        import rospkg
        identity_files['arena_waffle_model'] = Path(rospkg.RosPack().get_path('simulator_setup')) / 'robot/waffle_pi.model.yaml'
        arena_map = (ROOT / 'mission/arena_maps' /
                     ('waffle_train_%gm2' % args.room_area_m2))
        identity_files.update(tree_files(arena_map, 'arena_map'))
    config_identity['file_sha256'] = file_digests(identity_files)
    run_identity_sha256 = canonical_digest(config_identity)
    # Preserve the exact source/config identity in the durable run manifest as
    # well as in recovery.pt; final held-out metrics must identify the model
    # and implementation that produced them.
    manifest["run_identity_sha256"] = run_identity_sha256
    manifest["source_file_sha256"] = config_identity["file_sha256"]
    resume_state = None
    if args.resume:
        resume_state = torch.load(output / "recovery.pt", map_location="cpu", weights_only=False)
        if resume_state.get('schema') != SCHEMA or resume_state.get('config') != config_identity:
            raise ValueError("recovery checkpoint configuration does not match requested run")
    else:
        (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    policy=policy_for(cfg,device)
    if args.backend == "arena_flatland":
        # Arena Tween2 pedestrians follow fixed yoyo routes and do not react
        # reciprocally to the robot. Keep the ORCA expert for Gazebo, whose
        # SARL pedestrians are simulated as ORCA agents.
        expert=FlatlandScriptedCrowdExpert(cfg.waffle_limits.max_linear,
                                           cfg.waffle_limits.max_angular,
                                           cfg.env.time_step)
    else:
        expert=WaffleORCA(cfg.waffle_limits.max_linear,cfg.waffle_limits.max_angular,cfg.env.time_step)
    try:
        if args.probe_steps:
            robot.set_policy(expert)
            state=env.reset("train")
            observed=[]
            for i in range(args.probe_steps):
                observed.append(state)
                action=robot.act(state)
                state,reward,done,info=env.step(action)
                print("probe",i,"action",action,"reward",reward,"done",done,
                      "info",repr(info),
                      "actuation",(env.world.commands[-1] if args.backend == "gazebo" and env.world.commands else None),
                      "tracked_people",len(state.human_states),
                      "robot_pose_velocity",(state.self_state.px,state.self_state.py,
                                             state.self_state.theta,state.self_state.vx,state.self_state.vy),
                      "tracked_states",[(h.px,h.py,h.vx,h.vy) for h in state.human_states],
                      "sensor",getattr(env,"last_sensor_summary",{}),flush=True)
                if done: break
            manifest["probe_steps_completed"] = len(observed)
            manifest["probe_simulated_duration_s"] = float(env.global_time)
            manifest["probe_terminal_outcome"] = probe_terminal_outcome(info, done)
            policy.set_phase("val");robot.set_policy(policy);policy.set_env(env)
            action=robot.act(state)
            print("probe SARL action",action,flush=True)
            # Exercise the original imitation return builder and trainer on
            # real observations with synthetic probe rewards, without saving
            # a model or counting this probe as a training episode.
            sample_memory=ReplayMemory(100)
            sample_explorer=Explorer(env,robot,device,sample_memory,policy.gamma,target_policy=policy)
            sample_explorer.update_memory(observed,[None]*len(observed),[0.]*len(observed),True)
            sample_trainer=Trainer(policy.model,sample_memory,device,100)
            sample_trainer.optimizer=torch.optim.Adam(policy.model.parameters(),lr=.01)
            loss=sample_trainer.optimize_epoch(1)
            if not np.isfinite(loss): raise RuntimeError("non-finite probe training loss")
            print("probe imitation replay and optimization",len(sample_memory),float(loss),flush=True)
            manifest["status"]="probe_passed"
            (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
            return
        memory=ReplayMemory(100000)
        trainer=Trainer(policy.get_model(),memory,device,100)
        explorer=Explorer(env,robot,device,memory,policy.gamma,target_policy=policy)
        trainer.optimizer=torch.optim.Adam(policy.model.parameters(),lr=.01)
        backend_world = env.world if args.backend == 'gazebo' else None
        stage, start_episode, streak = 'imitation_data', 0, 0
        last_validation_episode, last_validation_record = -1, None
        if resume_state is not None:
            if resume_state['stage'] == 'reinforcement_learning':
                trainer.optimizer=torch.optim.Adam(policy.model.parameters(),lr=.001)
                explorer.update_target_model(policy.model)
            (stage, start_episode, streak, last_validation_episode,
             last_validation_record) = restore_checkpoint(
                resume_state, policy.model, trainer.optimizer, explorer.target_model,
                memory, env.scenarios, backend_world)
            reconcile_validation_records(output / "validation.jsonl",
                                         last_validation_episode, last_validation_record)
        def save_recovery(stage, episode, streak):
            state = capture_checkpoint(stage, episode, streak, policy.model, trainer.optimizer,
                                       explorer.target_model, memory, env.scenarios, backend_world,
                                       last_validation_episode, last_validation_record)
            state['config'] = config_identity
            save(output / 'recovery.pt', state)
        stop_requested = False
        def request_checkpoint(signum, _frame):
            nonlocal stop_requested
            stop_requested = True
            print("received signal", signum, "will checkpoint at next episode boundary", flush=True)
        previous_handlers = {signum: signal.signal(signum, request_checkpoint)
                             for signum in (signal.SIGINT, signal.SIGTERM)}
        if resume_state is not None:
            reconcile_training_outcomes(output / "training_outcomes.jsonl", stage, start_episode)
        robot.set_policy(expert)
        manifest["status"]=stage
        (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        if stop_requested and stage == "reinforcement_learning":
            save_recovery('reinforcement_learning', start_episode, streak)
            manifest["status"] = "interrupted_resumable"
            write_json_atomic(output / "manifest.json", manifest)
            return
        for episode in range(start_episode if stage == 'imitation_data' else 3000, 3000):
            outcome=explorer.run_k_episodes(1,"train",update_memory=True,imitation_learning=True,episode=episode)
            append_training_outcome(output / "training_outcomes.jsonl",
                                    {"stage":"imitation", "episode":episode+1,
                                     "replay_size":len(memory), **outcome})
            print("imitation",episode+1,"memory",len(memory),flush=True)
            if (episode+1)%50==0:
                save_recovery('imitation_data', episode+1, 0)
            if stop_requested:
                save_recovery('imitation_data', episode+1, 0)
                manifest["status"] = "interrupted_resumable"
                write_json_atomic(output / "manifest.json", manifest)
                return
        if not len(memory): raise RuntimeError("ORCA supplied no usable demonstration episodes")
        if stage == 'imitation_data':
            manifest["status"]="imitation_optimizing"
            (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
            trainer.optimize_epoch(50)
            save(output / "il_model.pt",policy.model.state_dict())
            explorer.update_target_model(policy.model)
            trainer.optimizer=torch.optim.Adam(policy.model.parameters(),lr=.001)
            start_episode, streak = 0, 0
            last_validation_episode, last_validation_record = -1, None
            save_recovery('reinforcement_learning', 0, 0)
        policy.set_env(env)
        robot.set_policy(policy)
        manifest["status"]="reinforcement_learning"
        (output / "manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        episode=start_episode
        while True:
            # A recovery checkpoint may already contain three distinct
            # successful validations even if the process stopped before it
            # wrote the terminal model/manifest.
            stop_reason = rl_training_stop_reason(episode, streak)
            if stop_reason == "validation_target_reached":
                break
            policy.set_epsilon(.5-(.4*min(episode,5000)/5000))
            if episode % VALIDATION_INTERVAL_EPISODES == 0 and episode != last_validation_episode:
                metrics=evaluate(env,robot,policy,VALIDATION_EPISODES)
                metrics["episode"]=episode
                streak=streak+1 if metrics["success_rate"]>=.9 and metrics["collision_rate"]<=.05 else 0
                last_validation_episode=episode
                last_validation_record=metrics
                # Persist the validation decision before writing its log row.
                # On recovery the saved row is idempotently materialized and
                # this episode cannot count toward the streak twice.
                save_recovery('reinforcement_learning', episode, streak)
                write_validation_record(output / "validation.jsonl", metrics)
                print("validation",metrics,"streak",streak,flush=True)
                if streak>=VALIDATION_TARGET_STREAK: break
                if stop_requested:
                    manifest["status"] = "interrupted_resumable"
                    write_json_atomic(output / "manifest.json", manifest)
                    return
            stop_reason = rl_training_stop_reason(episode, streak)
            if stop_reason == "rl_episode_limit_reached":
                manifest["status"] = "validation_target_not_reached"
                manifest["training_stop_reason"] = stop_reason
                manifest["rl_episodes_completed"] = episode
                write_json_atomic(output / "manifest.json", manifest)
                return
            robot.set_policy(policy)
            outcome=explorer.run_k_episodes(1,"train",update_memory=True,episode=episode)
            append_training_outcome(output / "training_outcomes.jsonl",
                                    {"stage":"reinforcement_learning", "episode":episode+1,
                                     "replay_size":len(memory), **outcome})
            trainer.optimize_batch(100)
            episode+=1
            if episode%50==0: explorer.update_target_model(policy.model)
            if episode%VALIDATION_INTERVAL_EPISODES==0:
                save_recovery('reinforcement_learning', episode, streak)
            if stop_requested:
                save_recovery('reinforcement_learning', episode, streak)
                manifest["status"] = "interrupted_resumable"
                write_json_atomic(output / "manifest.json", manifest)
                return
        converged_model = output / "converged_model.pt"
        save(converged_model,policy.model.state_dict())
        converged_model_sha256 = file_digests({"converged_model": converged_model})[
            "converged_model"]
        manifest["status"] = "heldout_evaluation"
        manifest["converged_model_sha256"] = converged_model_sha256
        write_json_atomic(output / "manifest.json", manifest)
        heldout_banks = [evaluate(env, robot, policy, 500, phase="test", first_case=bank * 500)
                         for bank in range(2)]
        heldout_ids = [case for bank in heldout_banks for case in bank["scenario_ids"]]
        heldout_seeds = [seed for bank in heldout_banks
                         for seed in bank["scenario_generation_seeds"]]
        if (len(heldout_ids) != 1000 or len(set(heldout_ids)) != 1000
                or len(heldout_seeds) != 1000 or len(set(heldout_seeds)) != 1000):
            raise RuntimeError("held-out evaluation banks do not contain 1000 distinct scenarios")
        if sum(len(bank["scenario_families"]) for bank in heldout_banks) != 1000:
            raise RuntimeError("held-out evaluation is missing scenario-family metadata")
        heldout_successes = sum(bank["successes"] for bank in heldout_banks)
        heldout_collisions = sum(bank["collisions"] for bank in heldout_banks)
        heldout = {"phase": "test", "episodes": 1000,
                   "successes": heldout_successes, "collisions": heldout_collisions,
                   "timeouts": 1000 - heldout_successes - heldout_collisions,
                   "success_rate": heldout_successes / 1000,
                   "collision_rate": heldout_collisions / 1000,
                   "scenario_ids": heldout_ids,
                   "scenario_generation_seeds": heldout_seeds,
                   "scenario_families": [family for bank in heldout_banks
                                         for family in bank.get("scenario_families", [])],
                   "scenario_family_counts": {
                       name: sum(bank.get("scenario_family_counts", {}).get(name, 0)
                                 for bank in heldout_banks)
                       for name in sorted({name for bank in heldout_banks
                                           for name in bank.get("scenario_family_counts", {})})},
                   "scenario_seed_banks": heldout_banks}
        family_outcomes = {}
        for bank in heldout_banks:
            for row in bank.get("episode_records", []):
                family = row["scenario_family"]
                counts = family_outcomes.setdefault(
                    family, {"episodes": 0, "ReachGoal": 0, "Collision": 0, "Timeout": 0})
                counts["episodes"] += 1
                counts[row["outcome"]] += 1
        for counts in family_outcomes.values():
            total = counts["episodes"]
            counts["success_rate"] = counts["ReachGoal"] / total
            counts["collision_rate"] = counts["Collision"] / total
            counts["timeout_rate"] = counts["Timeout"] / total
        heldout["scenario_family_outcomes"] = family_outcomes
        heldout["evaluation_protocol"] = HELDOUT_EVALUATION_PROTOCOL
        heldout["seed"] = args.seed
        heldout["run_identity_sha256"] = run_identity_sha256
        heldout["converged_model_sha256"] = converged_model_sha256
        heldout["source_file_sha256"] = config_identity["file_sha256"]
        heldout["training_backend"] = args.backend
        heldout["training_room_area_m2"] = args.room_area_m2
        heldout["training_human_speed_mps"] = args.human_speed
        heldout["training_episode_limit_s"] = args.episode_limit
        write_json_atomic(output / "heldout_test.json", heldout)
        manifest["heldout_test_status"] = "completed"
        manifest["heldout_test_protocol"] = heldout["evaluation_protocol"]
        manifest["heldout_test_episodes"] = heldout["episodes"]
        manifest["heldout_test_bank_count"] = len(heldout_banks)
        manifest["heldout_test_successes"] = heldout["successes"]
        manifest["heldout_test_collisions"] = heldout["collisions"]
        manifest["heldout_test_timeouts"] = heldout["timeouts"]
        manifest["status"]="validation_target_reached"
        write_json_atomic(output / "manifest.json", manifest)
    finally:
        if 'previous_handlers' in locals():
            for signum, previous_handler in previous_handlers.items():
                signal.signal(signum, previous_handler)
        env.close()


if __name__=="__main__":
    main()
