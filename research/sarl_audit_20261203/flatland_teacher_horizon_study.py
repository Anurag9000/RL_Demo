#!/usr/bin/env python3
"""Paired live Arena study of Flatland teacher forecast horizons.

Each fixed validation case is run once per human-speed/room cell using the
existing 2 s Flatland teacher for actuation. At every identical observed state
the 0.5 s and 2 s teachers are both evaluated. The script compares their
labels and, using the known Tween2 yoyo route only for offline scoring,
compares constant-velocity forecasts with the scheduled route at both horizons.
It does not train or change the SARL policy or simulator configuration.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from scripts.train_sarl_waffle import environment
from sarl_waffle.flatland_expert import FlatlandScriptedCrowdExpert


def yoyo_position(person, elapsed_s):
    start = np.asarray(person["start"], dtype=np.float64)
    goal = np.asarray(person["waypoints"][0], dtype=np.float64)
    delta = goal - start
    length = float(np.linalg.norm(delta))
    if length <= 0:
        return start
    speed = float(person["speed"])
    phase_distance = (max(0., elapsed_s) * speed) % (2. * length)
    along = phase_distance if phase_distance <= length else 2. * length - phase_distance
    return start + delta * (along / length)


def time_to_turn(person, elapsed_s):
    start = np.asarray(person["start"], dtype=np.float64)
    goal = np.asarray(person["waypoints"][0], dtype=np.float64)
    length = float(np.linalg.norm(goal - start))
    speed = float(person["speed"])
    if length <= 0 or speed <= 0:
        return math.inf
    distance = (max(0., elapsed_s) * speed) % (2. * length)
    return (length - distance if distance < length else 2. * length - distance) / speed


def scenario_key(case):
    geometry = {key: case[key] for key in ("robot_start", "robot_goal", "rectangles_m")}
    geometry["humans"] = [{key: person[key] for key in ("start", "radius", "waypoints")}
                          for person in case["humans"]]
    raw = json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def label(expert, state):
    action = expert.predict(state)
    return {"v": float(action.v), "w": float(action.r / expert.time_step)}


def assign_humans(expected, tracker, human_radius):
    # Match only detections accepted from the current scan. joint_state may
    # retain one-second predictions for missed detections; including those
    # made this an invalid detector-coverage estimate. Static scan proxies are
    # also deliberately excluded here.
    observed = []
    slots = []
    for slot in np.flatnonzero(tracker.seen):
        row = tracker.state[int(slot)]
        observed.append(SimpleNamespace(px=float(row[0]), py=float(row[1]),
                                        vx=float(row[2]), vy=float(row[3]),
                                        radius=float(human_radius)))
        slots.append(int(slot))
    if not observed or not expected:
        return []
    cost = np.asarray([[math.hypot(float(h.px) - p[0], float(h.py) - p[1])
                        for h in observed] for p in expected])
    rows, cols = linear_sum_assignment(cost)
    # Reject spatially implausible associations instead of treating every
    # detection as a match. The configured person radius is also the fixed
    # localization gate used in the earlier teacher forecast summaries.
    return [(int(i), observed[int(j)], float(cost[i, j]), slots[int(j)])
            for i, j in zip(rows, cols) if cost[i, j] <= human_radius]


def run_cell(run_root, output_root, area, speed, case_ids, seed, device,
             executed_horizons):
    output = output_root / ("a%g_h%g" % (area, speed))
    if output.exists():
        raise FileExistsError(str(output))
    output.mkdir(parents=True)
    env, robot, cfg = environment(run_root, output, seed, torch.device(device),
                                  episode_limit=50, human_speed=speed,
                                  time_step=0.5, backend="arena_flatland",
                                  room_area_m2=area)
    long_teacher = FlatlandScriptedCrowdExpert(cfg.waffle_limits.max_linear,
        cfg.waffle_limits.max_angular, cfg.env.time_step, horizon=2.0,
        safety_space=0.15, sample_dt=0.1)
    short_teacher = FlatlandScriptedCrowdExpert(cfg.waffle_limits.max_linear,
        cfg.waffle_limits.max_angular, cfg.env.time_step, horizon=0.5,
        safety_space=0.15, sample_dt=0.1)
    cases_path = output / "paired_cases.jsonl"
    rows_path = output / "observations.jsonl"
    summaries = []
    try:
        with cases_path.open("w") as case_log, rows_path.open("w") as rows_log:
            for executed_horizon in executed_horizons:
              for case_id in case_ids:
                try:
                    state = env.reset("val", case_index=case_id)
                except RuntimeError as exc:
                    if "sensor freshness validation" not in str(exc):
                        raise
                    case = env._next_case
                    summaries.append({
                        "case_id": None if case is None else case["id"],
                        "case_index": case_id,
                        "executed_teacher_horizon_s": executed_horizon,
                        "steps": 0, "label_disagreements": 0,
                        "reversal_window_steps": 0,
                        "outcome": "sensor_freshness_rejected",
                        "sensor_error": str(exc),
                        "reset_retries": getattr(env, "last_reset_sensor_retries", 0),
                        "sensor_summary": getattr(env, "last_sensor_summary", {}),
                    })
                    continue
                case = env._next_case
                entry = {"area_m2": area, "human_speed_mps": speed,
                         "executed_teacher_horizon_s": executed_horizon,
                         "case_index": case_id, "case_id": case["id"],
                         "scenario_seed": case["scenario_seed"],
                         "scenario_geometry_sha256": scenario_key(case),
                         "scenario": case}
                case_log.write(json.dumps(entry, sort_keys=True) + "\n")
                case_log.flush()
                episode = {"case_id": case["id"],
                           "executed_teacher_horizon_s": executed_horizon, "steps": 0,
                           "label_disagreements": 0, "reversal_window_steps": 0,
                           "cv_error_0p5_m": [], "cv_error_2p0_m": [],
                           "tracker_assignment_error_m": [], "outcome": "running"}
                for step in range(100):
                    sim_time = float(env.global_time)
                    plugin_elapsed = sim_time + 0.1  # reset settling advances 10 x 0.01 s
                    expected = [yoyo_position(person, plugin_elapsed)
                                for person in case["humans"]]
                    matches = assign_humans(expected, env.tracker, env.human_radius)
                    short_action = label(short_teacher, state)
                    long_action = label(long_teacher, state)
                    disagrees = (abs(short_action["v"] - long_action["v"]) > 1e-8 or
                                 abs(short_action["w"] - long_action["w"]) > 1e-8)
                    observed_by_person = {i: (h, error, slot)
                                          for i, h, error, slot in matches}
                    person_rows = []
                    reversal_window = False
                    for i, person in enumerate(case["humans"]):
                        tturn = time_to_turn(person, plugin_elapsed)
                        reversal_window |= tturn <= 2.0
                        match = observed_by_person.get(i)
                        record = {"person_index": i, "time_to_turn_s": tturn,
                                  "true_xy": expected[i].tolist(),
                                  "true_xy_at_0p5": yoyo_position(person, plugin_elapsed + .5).tolist(),
                                  "true_xy_at_2p0": yoyo_position(person, plugin_elapsed + 2.).tolist()}
                        if match is not None:
                            actor, error, slot = match
                            cv05 = math.hypot(float(actor.px) + float(actor.vx) * .5 -
                                               record["true_xy_at_0p5"][0],
                                               float(actor.py) + float(actor.vy) * .5 -
                                               record["true_xy_at_0p5"][1])
                            cv20 = math.hypot(float(actor.px) + float(actor.vx) * 2. -
                                               record["true_xy_at_2p0"][0],
                                               float(actor.py) + float(actor.vy) * 2. -
                                               record["true_xy_at_2p0"][1])
                            record.update({"observed_xy": [float(actor.px), float(actor.py)],
                                           "observed_vxy": [float(actor.vx), float(actor.vy)],
                                           "track_slot": slot,
                                           "assignment_error_m": error,
                                           "cv_error_0p5_m": cv05,
                                           "cv_error_2p0_m": cv20})
                            episode["tracker_assignment_error_m"].append(error)
                            episode["cv_error_0p5_m"].append(cv05)
                            episode["cv_error_2p0_m"].append(cv20)
                        person_rows.append(record)
                    row = {"area_m2": area, "human_speed_mps": speed,
                           "case_id": case["id"], "step": step, "sim_time_s": sim_time,
                           "robot_xytheta": [float(state.self_state.px), float(state.self_state.py),
                                              float(state.self_state.theta)],
                           "long_horizon_action_vw": [long_action["v"], long_action["w"]],
                           "short_horizon_action_vw": [short_action["v"], short_action["w"]],
                           "label_disagreement": disagrees,
                           "within_2s_of_turnaround": reversal_window,
                           "sensor_summary": dict(getattr(env, "last_sensor_summary", {})),
                           "fresh_detection_track_count": int(env.tracker.seen.sum()),
                           "active_track_count": int((np.isfinite(env.tracker.last) &
                               ((env.tracker.stamp - env.tracker.last) <= env.tracker.expiry)).sum()),
                           "humans": person_rows}
                    rows_log.write(json.dumps(row, sort_keys=True) + "\n")
                    rows_log.flush()
                    episode["steps"] += 1
                    episode["label_disagreements"] += int(disagrees)
                    episode["reversal_window_steps"] += int(reversal_window)
                    chosen_action = short_action if executed_horizon == 0.5 else long_action
                    try:
                        state, _reward, done, info = env.step(
                            type("Action", (), {"v": chosen_action["v"],
                                                 "r": chosen_action["w"] * env.time_step})())
                    except RuntimeError as exc:
                        if "sensor freshness validation" not in str(exc):
                            raise
                        episode["outcome"] = "sensor_freshness_rejected"
                        episode["sensor_error"] = str(exc)
                        break
                    if done:
                        episode["outcome"] = type(info).__name__
                        break
                summaries.append(episode)
    finally:
        env.close()
    summary = {"backend": "arena_flatland", "room_area_m2": area,
               "human_speed_mps": speed, "seed": seed, "case_ids": list(case_ids),
               "executed_horizons_s": list(executed_horizons),
               "imitation_teacher": {"long_horizon_s": 2., "short_horizon_s": .5,
                                      "safety_space_m": .15, "sample_dt_s": .1},
               "episodes": summaries}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--areas", type=float, nargs="+", default=[5., 10., 15.])
    parser.add_argument("--speeds", type=float, nargs="+", default=[.25, .5])
    parser.add_argument("--case-ids", type=int, nargs="+", default=[0, 1, 2, 4, 5, 6, 8, 9])
    parser.add_argument("--executed-horizons", type=float, nargs="+", default=[0.5, 2.0])
    parser.add_argument("--seed", type=int, default=457)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--single-cell-worker", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.run_root.resolve(strict=True)
    output_root = args.output_root.resolve()
    allowed = {(5., .25), (5., .5), (10., .25), (10., .5), (15., .25), (15., .5)}
    cells = {(float(area), float(speed)) for area in args.areas for speed in args.speeds}
    if not cells or not cells <= allowed:
        raise ValueError("study accepts only the configured 5/10/15 m2 and 0.25/0.50 m/s cells")
    if not args.case_ids or len(set(args.case_ids)) != len(args.case_ids) or any(i < 0 for i in args.case_ids):
        raise ValueError("case IDs must be unique nonnegative integers")
    if not args.executed_horizons or any(h not in (0.5, 2.0) for h in args.executed_horizons):
        raise ValueError("executed horizons must be 0.5 and/or 2.0 seconds")
    if args.single_cell_worker:
        if len(cells) != 1:
            raise ValueError("single-cell worker requires exactly one room/speed cell")
        if output_root.exists():
            raise FileExistsError(str(output_root))
        output_root.mkdir(parents=True)
        area, speed = next(iter(cells))
        summary = run_cell(root, output_root, area, speed,
                           args.case_ids, args.seed, args.device,
                           args.executed_horizons)
        (output_root / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"output_root": str(output_root), "cells": 1,
                          "episodes": len(summary["episodes"])}, sort_keys=True),
              flush=True)
        return

    if output_root.exists():
        raise FileExistsError(str(output_root))
    output_root.mkdir(parents=True)
    all_summaries = []
    # Each Flatland cell starts and stops an isolated ROS master. rospy caches
    # its master proxy and init_node state process-wide, so reusing this Python
    # process across cells sends parameters to a dead master (and cannot
    # initialize FlatlandEnv a second time). Run every cell in a fresh child.
    for area, speed in sorted(cells):
        cell_root = output_root / ("cell_a%g_h%g" % (area, speed))
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--run-root", str(root), "--output-root", str(cell_root),
                   "--areas", str(area), "--speeds", str(speed),
                   "--case-ids", *map(str, args.case_ids),
                   "--executed-horizons", *map(str, args.executed_horizons),
                   "--seed", str(args.seed), "--device", args.device,
                   "--single-cell-worker"]
        subprocess.run(command, check=True, env=os.environ.copy())
        all_summaries.append(json.loads((cell_root / "summary.json").read_text()))
    (output_root / "summary.json").write_text(
        json.dumps({"cells": all_summaries}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output_root": str(output_root),
                      "cells": len(all_summaries),
                      "episodes": sum(len(cell["episodes"]) for cell in all_summaries)},
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
