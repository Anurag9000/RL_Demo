#!/usr/bin/env python3
"""Launch every configured SARL speed/timeout combination without a job cap.

This launcher only starts jobs when invoked. Each run writes to a unique output
directory and log. It intentionally has no worker pool or concurrency limit.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("arena_flatland", "gazebo"), default="arena_flatland")
    parser.add_argument("--seed", type=int, default=457)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    matrix = json.loads(MATRIX.read_text())
    if len(matrix["runs"]) != matrix["run_count"]:
        raise ValueError("matrix run_count does not match the run list")
    root = args.run_root.resolve(strict=True)
    output_root = root / "experiments"
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    launches = []
    for spec in matrix["runs"]:
        human = spec["human_preferred_speed_mps"]
        limit = spec["episode_limit_seconds"]
        run_id = f"sarl_h{slug(human)}_t{limit}_dt{slug(matrix['simulation_step_seconds'])}"
        output = output_root / run_id
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        command = [sys.executable, str(TRAINER), "--run-root", str(root),
                   "--output", str(output), "--seed", str(args.seed),
                   "--device", args.device, "--human-speed", str(human),
                   "--backend", args.backend,
                   "--episode-limit", str(limit), "--time-step",
                   str(matrix["simulation_step_seconds"]), "--disable-gate"]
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
