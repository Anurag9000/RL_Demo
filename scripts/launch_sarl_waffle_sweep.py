#!/usr/bin/env python3
"""Launch every configured SARL speed/timeout/backend combination sequentially.

By default each speed/timeout condition runs on both Arena Flatland and Gazebo.
Each run writes to a unique output directory and log. Jobs run one at a time so
the full cross product cannot enqueue dozens of CUDA learners on one device.
"""
import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "mission/profiles/sarl_waffle_human_speed_episode_limit_sweep.json"
TRAINER = ROOT / "scripts/train_sarl_waffle.py"
_PODMAN_SERVICE = None


def ensure_gazebo_worker(runtime, image, run_root):
    """Extract the worker binary from the exact nested-simulator image."""
    build = Path(run_root) / "build"
    build.mkdir(parents=True, exist_ok=True)
    target = build / "waffle_gazebo_worker_avoidance_v1"
    temp = build / (".waffle_gazebo_worker_" + uuid.uuid4().hex)
    container = None
    try:
        container = subprocess.check_output(
            [runtime, "create", "--name", "sarl-worker-extract-" + uuid.uuid4().hex, image],
            text=True, timeout=60).strip()
        subprocess.run([runtime, "cp", container + ":/usr/local/bin/waffle_gazebo_worker",
                        str(temp)], check=True, timeout=60)
        if not temp.is_file() or temp.stat().st_size == 0:
            raise RuntimeError("Gazebo worker image contained no worker binary")
        temp.chmod(0o755)
        if target.exists():
            if target.read_bytes() != temp.read_bytes():
                raise FileExistsError("run root already contains a different Gazebo worker: " + str(target))
        else:
            temp.replace(target)
        if not os.access(target, os.X_OK):
            raise PermissionError("extracted Gazebo worker is not executable: " + str(target))
    finally:
        temp.unlink(missing_ok=True)
        if container:
            subprocess.run([runtime, "rm", container], check=False, timeout=60,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_podman_api(runtime, socket_path, log_path):
    """Expose this user's rootless Podman API only for nested Gazebo workers."""
    global _PODMAN_SERVICE
    socket_path = Path(socket_path)
    if socket_path.is_socket():
        return
    if socket_path.exists():
        raise RuntimeError("Podman socket path exists but is not a Unix socket: " + str(socket_path))
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    log = Path(log_path).open("a")
    _PODMAN_SERVICE = subprocess.Popen(
        [runtime, "system", "service", "--time=0", "unix://" + str(socket_path)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    def stop_service():
        if _PODMAN_SERVICE is not None and _PODMAN_SERVICE.poll() is None:
            _PODMAN_SERVICE.terminate()
            try:
                _PODMAN_SERVICE.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _PODMAN_SERVICE.kill()
                _PODMAN_SERVICE.wait()
        log.close()

    atexit.register(stop_service)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if _PODMAN_SERVICE.poll() is not None:
            raise RuntimeError("rootless Podman API exited; inspect " + str(log_path))
        if socket_path.is_socket():
            return
        time.sleep(.1)
    raise TimeoutError("rootless Podman API socket did not appear: " + str(socket_path))


def slug(value):
    return re.sub(r"\.", "p", f"{value:g}")


def execute_sequential(launches):
    """Run a prepared sweep serially; stop on failure or interrupt."""
    child = None
    try:
        for run_id, command, log_path in launches:
            with log_path.open("x") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            print(f"launched {run_id} pid={child.pid}", flush=True)
            status = child.wait()
            print(f"finished {run_id} exit={status}", flush=True)
            if status:
                raise SystemExit(f"failed run: {run_id} exit={status}; remaining jobs were not launched")
    except KeyboardInterrupt:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait()
        raise


def in_container(command, run_root, image, runtime, gpu_passthrough, device,
                 image_identity=None, backend=None, gazebo_worker_image=None,
                 podman_socket=None, podman_remote_client=None):
    """Wrap one trainer command in the prepared Noetic image when requested."""
    if not image:
        return command
    container = [runtime, "run", "--rm", "--network", "host", "--ipc", "host"]
    if image_identity:
        container.extend(["-e", "SARL_TRAINING_IMAGE_ID=" + image_identity])
    if backend == "gazebo":
        if not gazebo_worker_image or not podman_socket:
            raise ValueError("Gazebo container jobs require a worker image and host Podman socket")
        if podman_remote_client is None:
            raise ValueError("Gazebo container jobs require the official static Podman remote client")
        podman_client = Path(podman_remote_client).resolve(strict=True)
        if not os.access(podman_client, os.X_OK):
            raise PermissionError("Podman remote client is not executable: " + str(podman_client))
        if not Path(podman_socket).is_socket():
            raise FileNotFoundError("rootless Podman API socket is not active: " + str(podman_socket))
        model_root = ROOT / "gazebo_sim/models"
        required_models = (
            "turtlebot3_waffle_pi/model.sdf",
            "turtlebot3_common/meshes/bases/waffle_pi_base.stl",
            "turtlebot3_common/meshes/sensors/lds.stl",
            "turtlebot3_common/meshes/wheels/left_tire.stl",
            "turtlebot3_common/meshes/wheels/right_tire.stl",
        )
        missing = [str(model_root / item) for item in required_models
                   if not (model_root / item).is_file()]
        if missing:
            raise FileNotFoundError("pinned Waffle Pi Harmonic resources are missing: " + ", ".join(missing))
        container.extend([
            "-v", f"{podman_client}:/usr/bin/podman:ro",
            "-v", f"{podman_socket}:/run/podman/podman.sock",
            "-v", f"{model_root}:{model_root}:ro",
            "-e", "CONTAINER_HOST=unix:///run/podman/podman.sock",
            "-e", "WAFFLE_GAZEBO_PODMAN_IMAGE=" + gazebo_worker_image,
            "-e", "WAFFLE_GAZEBO_RESOURCE_PATH=" + str(model_root),
            "-e", "WAFFLE_GAZEBO_CONTAINER_RESOURCE_PATH=/opt/rl-demo/gazebo_sim/models",
        ])
    if device.startswith("cuda"):
        if gpu_passthrough == "cdi":
            container.extend(["--device", "nvidia.com/gpu=all"])
        else:
            # H100's Podman host has no CDI registration. Pass only the
            # requested GPU plus the control/UVM nodes and the host driver.
            suffix = device.partition(":")[2]
            gpu_index = int(suffix) if suffix else 0
            for node in (f"/dev/nvidia{gpu_index}", "/dev/nvidiactl",
                         "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"):
                if not Path(node).exists():
                    raise FileNotFoundError(f"required NVIDIA device is missing: {node}")
                container.extend(["--device", node])
            driver = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").resolve(strict=True)
            container.extend(["-v", f"{driver}:/usr/local/lib/libcuda.so.1:ro",
                              "-e", "LD_LIBRARY_PATH=/usr/local/lib"])
    container.extend(["-v", f"{run_root}:{run_root}", image,
                      "python3", "/opt/rl-demo/scripts/train_sarl_waffle.py"])
    # Host command layout is interpreter, trainer path, then trainer arguments.
    container.extend(command[2:])
    return container


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("both", "arena_flatland", "gazebo"), default="both",
                        help="simulator backend(s); default runs every condition on both")
    parser.add_argument("--container-image", help="run each job inside this prepared simulator image")
    parser.add_argument("--container-runtime", default="podman")
    parser.add_argument("--gazebo-worker-image", default=os.environ.get("WAFFLE_GAZEBO_PODMAN_IMAGE"),
                        help="qualified host Podman image for the nested Gazebo worker")
    parser.add_argument("--podman-socket", type=Path,
                        default=Path(f"/run/user/{os.getuid()}/podman/podman.sock"),
                        help="active rootless host Podman API socket for Gazebo jobs")
    parser.add_argument("--podman-remote-client", type=Path,
                        help="official static podman-remote client mounted inside training containers")
    parser.add_argument("--gpu-passthrough", choices=("direct", "cdi"), default="direct",
                        help="GPU exposure for container jobs; direct supports hosts without CDI")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, default=457,
                            help="single policy-training seed (default: 457)")
    seed_group.add_argument("--seeds", type=int, nargs="+",
                            help="independent policy-training seeds; runs the full matrix once per seed")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else [args.seed]
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(seed < 0 or seed > 0xFFFFFFFF for seed in seeds)):
        raise ValueError("training seeds must be unique unsigned 32-bit integers")
    image_identity = None
    if args.container_image:
        image_identity = subprocess.check_output(
            [args.container_runtime, "image", "inspect", "--format", "{{.Id}}",
             args.container_image], text=True, timeout=30).strip()
        if not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", image_identity):
            raise ValueError("container runtime did not return an immutable training image ID")
    matrix = json.loads(MATRIX.read_text())
    expected_per_backend = matrix["run_count_per_backend_room_area"]
    if len(matrix["runs"]) != expected_per_backend:
        raise ValueError("matrix per-backend run count does not match the run list")
    rooms = tuple(matrix["room_areas_m2"])
    speeds = tuple(matrix["human_preferred_speeds_mps"])
    limits = tuple(matrix["episode_limits_seconds"])
    backends = tuple(matrix["simulator_backends"])
    run_pairs = [(row["human_preferred_speed_mps"], row["episode_limit_seconds"])
                 for row in matrix["runs"]]
    expected_pairs = {(speed, limit) for speed in speeds for limit in limits}
    if (len(set(rooms)) != len(rooms) or len(set(speeds)) != len(speeds)
            or len(set(limits)) != len(limits) or set(backends) != {"arena_flatland", "gazebo"}
            or len(run_pairs) != len(set(run_pairs)) or set(run_pairs) != expected_pairs):
        raise ValueError("sweep rows do not exactly cover unique speed/limit pairs and both backends")
    if (matrix.get("backend_count", 1) * matrix["room_area_count"] * expected_per_backend
            != matrix["run_count"]):
        raise ValueError("matrix total run_count does not match its dimensions")
    root = args.run_root.resolve(strict=True)
    remote_client = args.podman_remote_client or root / "build/podman-remote-static"
    output_root = root / "experiments"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    launches = []
    selected_backends = backends if args.backend == "both" else (args.backend,)
    if (not args.dry_run and args.container_image and "gazebo" in selected_backends):
        if not args.gazebo_worker_image:
            raise ValueError("--gazebo-worker-image is required for Gazebo container jobs")
        ensure_gazebo_worker(args.container_runtime, args.gazebo_worker_image, root)
        start_podman_api(args.container_runtime, args.podman_socket,
                         logs / "podman-api.log")
    for spec in matrix["runs"]:
        human = spec["human_preferred_speed_mps"]
        limit = spec["episode_limit_seconds"]
        for seed in seeds:
            for backend in selected_backends:
                for area in matrix["room_areas_m2"]:
                    # Keep each policy-training seed in a distinct output/log root.
                    run_id = (f"sarl_{backend}_s{seed}_a{slug(area)}_h{slug(human)}_t{limit}_"
                              f"dt{slug(matrix['simulation_step_seconds'])}")
                    output = output_root / run_id
                    if output.exists():
                        raise FileExistsError(f"refusing to overwrite {output}")
                    command = [sys.executable, str(TRAINER), "--run-root", str(root),
                               "--output", str(output), "--seed", str(seed),
                               "--device", args.device, "--human-speed", str(human),
                               "--backend", backend,
                               "--room-area-m2", str(area),
                               "--episode-limit", str(limit), "--time-step",
                               str(matrix["simulation_step_seconds"])]
                    if backend == "gazebo":
                        command.append("--disable-gate")
                    command = in_container(command, root, args.container_image,
                                           args.container_runtime, args.gpu_passthrough, args.device,
                                           image_identity, backend,
                                           args.gazebo_worker_image if backend == "gazebo" else None,
                                           args.podman_socket if backend == "gazebo" else None,
                                           remote_client if backend == "gazebo" else None)
                    launches.append((run_id, command, logs / f"{run_id}.log"))

    expected_launches = (len(matrix["runs"]) * len(selected_backends)
                         * len(matrix["room_areas_m2"]) * len(seeds))
    if len(launches) != expected_launches:
        raise RuntimeError("prepared sweep does not cover every selected seed/configuration")

    if args.dry_run:
        for run_id, command, log in launches:
            print(json.dumps({"run_id": run_id, "command": command, "log": str(log)}))
        return

    execute_sequential(launches)


if __name__ == "__main__":
    main()
