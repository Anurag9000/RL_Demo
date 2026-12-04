"""Integrity checks for paired, per-case SARL held-out reports."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.aggregate_sarl_heldout import PROTOCOL, read_run, summarize


def _counts(rows):
    counts = {name: sum(row["outcome"] == name for row in rows)
              for name in ("ReachGoal", "Collision", "Timeout")}
    return counts


def _family_counts(rows):
    return {name: sum(row["scenario_family"] == name for row in rows)
            for name in sorted({row["scenario_family"] for row in rows})}


def _make_run(root, seed):
    run = root / ("seed-%d" % seed)
    run.mkdir()
    model = run / "converged_model.pt"
    model.write_bytes(("model-%d" % seed).encode())
    model_digest = hashlib.sha256(model.read_bytes()).hexdigest()
    rows = []
    for index in range(1000):
        rows.append({
            "episode_index": index % 500,
            "scenario_id": "paper-test-%d" % index,
            "scenario_generation_seed": 1000 + index,
            "scenario_family": "static_block" if index % 4 == 3 else "circle_crossing",
            "outcome": ("ReachGoal", "Collision", "Timeout")[index % 3],
            "decision_steps": 10,
            "executed_actions": 10,
            "simulated_duration_s": 5.0,
            "final_goal_error_m": 1.0,
        })
    banks = []
    for bank_index in range(2):
        bank_rows = rows[bank_index * 500:(bank_index + 1) * 500]
        counts = _counts(bank_rows)
        families = [row["scenario_family"] for row in bank_rows]
        banks.append({
            "phase": "test", "episodes": 500, "episode_records": bank_rows,
            "successes": counts["ReachGoal"], "collisions": counts["Collision"],
            "timeouts": counts["Timeout"],
            "success_rate": counts["ReachGoal"] / 500,
            "collision_rate": counts["Collision"] / 500,
            "scenario_ids": [row["scenario_id"] for row in bank_rows],
            "scenario_generation_seeds": [row["scenario_generation_seed"] for row in bank_rows],
            "scenario_families": families,
            "scenario_family_counts": _family_counts(bank_rows),
        })
    counts = _counts(rows)
    family_outcomes = {}
    for row in rows:
        group = family_outcomes.setdefault(
            row["scenario_family"], {"episodes": 0, "ReachGoal": 0,
                                     "Collision": 0, "Timeout": 0})
        group["episodes"] += 1
        group[row["outcome"]] += 1
    for group in family_outcomes.values():
        total = group["episodes"]
        group["success_rate"] = group["ReachGoal"] / total
        group["collision_rate"] = group["Collision"] / total
        group["timeout_rate"] = group["Timeout"] / total
    source_hashes = {"trainer": "source-digest"}
    report = {
        "phase": "test", "episodes": 1000,
        "successes": counts["ReachGoal"], "collisions": counts["Collision"],
        "timeouts": counts["Timeout"], "success_rate": counts["ReachGoal"] / 1000,
        "collision_rate": counts["Collision"] / 1000,
        "scenario_ids": [row["scenario_id"] for row in rows],
        "scenario_generation_seeds": [row["scenario_generation_seed"] for row in rows],
        "scenario_families": [row["scenario_family"] for row in rows],
        "scenario_family_counts": _family_counts(rows),
        "scenario_family_outcomes": family_outcomes,
        "scenario_seed_banks": banks, "evaluation_protocol": PROTOCOL,
        "seed": seed, "run_identity_sha256": "run-%d" % seed,
        "converged_model_sha256": model_digest,
        "source_file_sha256": source_hashes,
        "training_backend": "arena_flatland", "training_room_area_m2": 5.0,
        "training_human_speed_mps": 0.25, "training_episode_limit_s": 50,
    }
    manifest = {
        "heldout_test_episodes": 1000, "heldout_test_bank_count": 2,
        "run_identity_sha256": report["run_identity_sha256"],
        "source_file_sha256": source_hashes,
        "converged_model_sha256": model_digest, "seed": seed,
        "heldout_test_status": "completed", "heldout_test_protocol": PROTOCOL,
        "status": "validation_target_reached",
        "heldout_test_successes": counts["ReachGoal"],
        "heldout_test_collisions": counts["Collision"],
        "heldout_test_timeouts": counts["Timeout"],
        "simulator_backend": "arena_flatland", "room_area_m2": 5.0,
        "human_preferred_speed_mps": 0.25, "episode_limit_s": 50,
        "time_step": 0.5, "human_count": 5, "human_radius_m": 0.3,
        "robot_speed_mps": 0.2, "robot_command_limit_mps": 0.2,
        "robot_radius_m": 0.208, "robot_yaw_limit_radps": 1.82,
        "human_motion_model": "Arena Flatland Tween2 scripted routes",
        "scenarios": "circle crossing and static block",
        "training_image_id": "sha256:arena-image",
        "gazebo_worker_image_id": None,
    }
    (run / "heldout_test.json").write_text(json.dumps(report))
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run


def test_aggregator_accepts_only_matching_complete_two_bank_runs(tmp_path):
    first = _make_run(tmp_path, 11)
    second = _make_run(tmp_path, 12)
    aggregate = summarize([read_run(first / "heldout_test.json"),
                           read_run(second / "heldout_test.json")])
    assert aggregate["matched_scenario_count"] == 1000
    assert aggregate["policy_seed_count"] == 2
    assert aggregate["scenario_set_sha256"]


def test_aggregator_rejects_misbanked_case_and_missing_image_identity(tmp_path):
    run = _make_run(tmp_path, 11)
    report_path = run / "heldout_test.json"
    report = json.loads(report_path.read_text())
    report["scenario_seed_banks"][0]["episode_records"][0]["scenario_id"] = "paper-test-500"
    report_path.write_text(json.dumps(report))
    try:
        read_run(report_path)
    except ValueError as exc:
        assert "expected ID/index" in str(exc)
    else:
        raise AssertionError("misbanked held-out case was accepted")

    run = _make_run(tmp_path, 12)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["training_image_id"] = None
    manifest_path.write_text(json.dumps(manifest))
    try:
        read_run(run / "heldout_test.json")
    except ValueError as exc:
        assert "image identity" in str(exc)
    else:
        raise AssertionError("held-out report without image identity was accepted")
