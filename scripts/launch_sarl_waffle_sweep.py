#!/usr/bin/env python3
"""Launch every configured SARL speed/timeout/backend combination without a job cap.

By default each speed/timeout condition runs on both Arena Flatland and Gazebo.
Each run writes to a unique output directory and log. It intentionally has no
worker pool or concurrency limit.
"""
import argparse
import json
import re
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "mission/profiles/sarl_waffle_human_speed_episode_limit_sweep.json"
TRAINER = ROOT / "scripts/train_sarl_waffle.py"


def slug(value):
    return re.sub(r"\.", "p", f"{value:g}")


def in_container(command, run_root, image, runtime, gpu_passthrough, device):
    """Wrap one trainer command in the prepared Noetic image when requested."""
    if not image:
        return command
    container = [runtime, "run", "--rm", "--network", "host", "--ipc", "host"]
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
    parser.add_argument("--gpu-passthrough", choices=("direct", "cdi"), default="direct",
                        help="GPU exposure for container jobs; direct supports hosts without CDI")
    parser.add_argument("--seed", type=int, default=457)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    matrix = json.loads(MATRIX.read_text())
    expected_per_backend = matrix["run_count_per_backend_room_area"]
    if len(matrix["runs"]) != expected_per_backend:
        raise ValueError("matrix per-backend run count does not match the run list")
    if (matrix.get("backend_count", 1) * matrix["room_area_count"] * expected_per_backend
            != matrix["run_count"]):
        raise ValueError("matrix total run_count does not match its dimensions")
    root = args.run_root.resolve(strict=True)
    output_root = root / "experiments"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    launches = []
    backends = ("arena_flatland", "gazebo") if args.backend == "both" else (args.backend,)
    for spec in matrix["runs"]:
        human = spec["human_preferred_speed_mps"]
        limit = spec["episode_limit_seconds"]
        for backend in backends:
          for area in matrix["room_areas_m2"]:
            run_id = (f"sarl_{backend}_a{slug(area)}_h{slug(human)}_t{limit}_"
                      f"dt{slug(matrix['simulation_step_seconds'])}")
            output = output_root / run_id
            if output.exists():
                raise FileExistsError(f"refusing to overwrite {output}")
            command = [sys.executable, str(TRAINER), "--run-root", str(root),
                       "--output", str(output), "--seed", str(args.seed),
                       "--device", args.device, "--human-speed", str(human),
                       "--backend", backend,
                       "--room-area-m2", str(area),
                       "--episode-limit", str(limit), "--time-step",
                       str(matrix["simulation_step_seconds"])]
            if backend == "gazebo":
                command.append("--disable-gate")
            command = in_container(command, root, args.container_image,
                                   args.container_runtime, args.gpu_passthrough, args.device)
            launches.append((run_id, command, logs / f"{run_id}.log"))

    if args.dry_run:
        for run_id, command, log in launches:
            print(json.dumps({"run_id": run_id, "command": command, "log": str(log)}))
        return

    children = []
    try:
        for run_id, command, log_path in launches:
            with log_path.open("x") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            children.append((run_id, child))
            print(f"launched {run_id} pid={child.pid}", flush=True)
        failed = []
        for run_id, child in children:
            status = child.wait()
            print(f"finished {run_id} exit={status}", flush=True)
            if status:
                failed.append((run_id, status))
        if failed:
            raise SystemExit(f"failed runs: {failed}")
    except KeyboardInterrupt:
        for _, child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for _, child in children:
            child.wait()
        raise


if __name__ == "__main__":
    main()
