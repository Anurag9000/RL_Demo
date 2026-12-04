#!/usr/bin/env python3
"""Audit and pair independent SARL held-out reports without running episodes."""
import argparse
import hashlib
import json
from pathlib import Path


PROTOCOL = "sarl_two_disjoint_500_case_test_banks_v2"
OUTCOMES = ("ReachGoal", "Collision", "Timeout")
CONDITION_FIELDS = (
    "simulator_backend", "room_area_m2", "human_preferred_speed_mps",
    "episode_limit_s", "time_step", "human_count", "human_radius_m",
    "robot_speed_mps", "robot_command_limit_mps", "robot_radius_m",
    "robot_yaw_limit_radps", "human_motion_model", "scenarios",
)


def load_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_run(report_path):
    report_path = Path(report_path).resolve()
    if report_path.name != "heldout_test.json":
        raise ValueError("expected a heldout_test.json report: " + str(report_path))
    manifest_path = report_path.with_name("manifest.json")
    model_path = report_path.with_name("converged_model.pt")
    if not manifest_path.is_file() or not model_path.is_file():
        raise ValueError("held-out report must have sibling manifest and converged_model.pt: "
                         + str(report_path.parent))
    report = load_json(report_path)
    manifest = load_json(manifest_path)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if report.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("unsupported held-out protocol in " + str(report_path))
    if report.get("episodes") != 1000 or manifest.get("heldout_test_episodes") != 1000:
        raise ValueError("each run must contain exactly 1000 held-out episodes")
    if report.get("run_identity_sha256") != manifest.get("run_identity_sha256"):
        raise ValueError("report/manifest run identity mismatch")
    if report.get("source_file_sha256") != manifest.get("source_file_sha256"):
        raise ValueError("report/manifest source digest map mismatch")
    if report.get("converged_model_sha256") != manifest.get("converged_model_sha256"):
        raise ValueError("report/manifest model digest mismatch")
    if report.get("converged_model_sha256") != model_sha:
        raise ValueError("converged model file digest mismatch")
    if report.get("seed") != manifest.get("seed"):
        raise ValueError("report/manifest policy-training seed mismatch")
    if manifest.get("heldout_test_status") != "completed":
        raise ValueError("manifest does not mark held-out evaluation complete")
    if manifest.get("heldout_test_protocol") != PROTOCOL:
        raise ValueError("manifest protocol does not match report protocol")
    if manifest.get("status") != "validation_target_reached":
        raise ValueError("manifest does not confirm the validation stop criterion was met")
    banks = report.get("scenario_seed_banks", [])
    if len(banks) != 2 or any(bank.get("episodes") != 500
                              or len(bank.get("episode_records", [])) != 500
                              for bank in banks):
        raise ValueError("report must contain two complete 500-case test banks")

    records = [row for bank in banks
               for row in bank.get("episode_records", [])]
    if len(records) != 1000:
        raise ValueError("report must contain one episode record per held-out case")
    by_id = {}
    for row in records:
        case_id = row.get("scenario_id")
        seed = row.get("scenario_generation_seed")
        family = row.get("scenario_family")
        outcome = row.get("outcome")
        if not isinstance(case_id, str) or not isinstance(seed, int):
            raise ValueError("held-out case record lacks a valid ID or generation seed")
        if not isinstance(family, str) or outcome not in OUTCOMES:
            raise ValueError("held-out case record has invalid family or outcome")
        if case_id in by_id:
            raise ValueError("held-out report repeats scenario ID " + case_id)
        by_id[case_id] = row
    if set(by_id) != set(report.get("scenario_ids", [])):
        raise ValueError("case records and scenario_ids do not match")
    if (len(report.get("scenario_ids", [])) != 1000
            or len(set(report.get("scenario_ids", []))) != 1000):
        raise ValueError("scenario ID index is not exactly 1000 unique cases")
    if len(set(row["scenario_generation_seed"] for row in records)) != 1000:
        raise ValueError("held-out generation seeds are not unique")
    if sorted(row["scenario_generation_seed"] for row in records) != sorted(
            report.get("scenario_generation_seeds", [])):
        raise ValueError("case records and generation-seed index do not match")
    condition = {field: manifest.get(field) for field in CONDITION_FIELDS}
    if any(value is None for value in condition.values()):
        raise ValueError("manifest is missing condition fields needed for paired aggregation")
    outcome_counts = {name: sum(row["outcome"] == name for row in records)
                      for name in OUTCOMES}
    if any(report.get(key) != outcome_counts[outcome]
           for key, outcome in (("successes", "ReachGoal"), ("collisions", "Collision"),
                                ("timeouts", "Timeout"))):
        raise ValueError("aggregate outcome counts disagree with per-case records")
    return {
        "path": str(report_path), "report": report, "manifest": manifest,
        "condition": condition, "records": by_id,
        "seed": report.get("seed"), "model_sha256": model_sha,
        "source_file_sha256": report["source_file_sha256"],
        "image_identity": (manifest.get("training_image_id"),
                           manifest.get("gazebo_worker_image_id")),
    }


def summarize(runs):
    if len(runs) < 2:
        raise ValueError("paired held-out aggregation requires at least two policy seeds")
    seeds = [run["seed"] for run in runs]
    models = [run["model_sha256"] for run in runs]
    if any(not isinstance(seed, int) for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("runs must have distinct integer policy-training seeds")
    if len(set(models)) != len(models):
        raise ValueError("runs must use distinct converged model files")
    condition = runs[0]["condition"]
    if any(run["condition"] != condition for run in runs[1:]):
        raise ValueError("runs have different simulator/training conditions")
    if any(run["source_file_sha256"] != runs[0]["source_file_sha256"]
           or run["image_identity"] != runs[0]["image_identity"] for run in runs[1:]):
        raise ValueError("runs do not share the same source and simulator image identity")
    reference_ids = set(runs[0]["records"])
    if any(set(run["records"]) != reference_ids for run in runs[1:]):
        raise ValueError("runs do not evaluate the same scenario IDs")
    for case_id in reference_ids:
        reference = runs[0]["records"][case_id]
        for run in runs[1:]:
            row = run["records"][case_id]
            if (row["scenario_generation_seed"], row["scenario_family"]) != (
                    reference["scenario_generation_seed"], reference["scenario_family"]):
                raise ValueError("case seed/family mismatch for " + case_id)

    per_run = []
    paired = {}
    family_paired = {}
    for run in runs:
        rows = list(run["records"].values())
        outcome_counts = {name: sum(row["outcome"] == name for row in rows)
                          for name in OUTCOMES}
        per_family = {}
        for row in rows:
            group = per_family.setdefault(row["scenario_family"],
                                          {name: 0 for name in OUTCOMES})
            group[row["outcome"]] += 1
        per_run.append({
            "seed": run["seed"], "model_sha256": run["model_sha256"],
            "run_identity_sha256": run["report"]["run_identity_sha256"],
            "episodes": len(rows), "outcomes": outcome_counts,
            "outcome_rates": {name: count / len(rows)
                              for name, count in outcome_counts.items()},
            "scenario_family_outcomes": {
                family: {"episodes": sum(counts.values()), "counts": counts,
                         "rates": {name: count / sum(counts.values())
                                   for name, count in counts.items()}}
                for family, counts in sorted(per_family.items())},
        })

    for case_id in reference_ids:
        family = runs[0]["records"][case_id]["scenario_family"]
        pair_key = "|".join(run["records"][case_id]["outcome"] for run in runs)
        paired[pair_key] = paired.get(pair_key, 0) + 1
        family_key = family + "|" + pair_key
        family_paired[family_key] = family_paired.get(family_key, 0) + 1

    n_runs = len(runs)
    n_cases = len(reference_ids)
    pooled = {name: sum(row["outcomes"][name] for row in per_run)
              for name in OUTCOMES}
    return {
        "protocol": PROTOCOL,
        "runs": per_run,
        "condition": condition,
        "matched_scenario_count": n_cases,
        "policy_seed_count": n_runs,
        "pooled_outcomes": pooled,
        "pooled_outcome_rates": {name: count / (n_runs * n_cases)
                                 for name, count in pooled.items()},
        "paired_outcome_patterns": dict(sorted(paired.items())),
        "paired_outcome_patterns_by_family": dict(sorted(family_paired.items())),
        "scenario_set_sha256": canonical_sha256(sorted(
            (case_id, runs[0]["records"][case_id]["scenario_generation_seed"],
             runs[0]["records"][case_id]["scenario_family"])
            for case_id in reference_ids)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="run directories or heldout_test.json files")
    parser.add_argument("--output", type=Path, help="write aggregate JSON (default: stdout)")
    args = parser.parse_args()
    report_paths = [Path(path) / "heldout_test.json" if Path(path).is_dir() else Path(path)
                    for path in args.reports]
    result = summarize([read_run(path) for path in report_paths])
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
