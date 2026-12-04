"""Verify the SARL train/validation/test seed ranges and held-out banks."""
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/sarl"))

from sarl_waffle.scenarios import PaperScenarios
from crowd_sim.envs.utils.info import ReachGoal
from scripts.train_sarl_waffle import evaluate


def main():
    scenarios = PaperScenarios(seed=0, room_area_m2=5.)
    assert scenarios.env.case_size["val"] == 100
    assert scenarios.env.case_size["test"] == 1000

    val = [scenarios.generate("val", case=i) for i in range(100)]
    assert [row["scenario_seed"] for row in val] == list(range(100))
    val_signatures = [tuple(row["robot_start"] + row["robot_goal"] +
                            [v for person in row["humans"]
                             for v in person["start"] + person["waypoints"][0]]) for row in val]
    assert len(set(val_signatures)) == 100

    bank0 = [scenarios.generate("test", case=i) for i in range(500)]
    bank1 = [scenarios.generate("test", case=i + 500) for i in range(500)]
    seeds = [row["scenario_seed"] for row in bank0 + bank1]
    ids = [row["id"] for row in bank0 + bank1]
    signatures = [tuple(row["robot_start"] + row["robot_goal"] +
                        [v for person in row["humans"]
                         for v in person["start"] + person["waypoints"][0]])
                  for row in bank0 + bank1]
    assert seeds == list(range(1000, 2000))
    assert len(set(ids)) == 1000 and len(set(seeds)) == 1000
    assert len(set(signatures)) == 1000
    assert all(row["scenario_seed"] >= 1000 for row in bank0 + bank1)
    assert sum(row["family"] == "static_block" for row in bank0) == 125
    assert sum(row["family"] == "static_block" for row in bank1) == 125
    assert all(len(row["rectangles_m"]) == (1 if row["family"] == "static_block" else 0)
               for row in bank0 + bank1)

    train = PaperScenarios(seed=0, room_area_m2=5.)
    first_train = train.generate("train")
    assert first_train["scenario_seed"] == 2000
    assert set(seeds).isdisjoint({first_train["scenario_seed"]})
    assert train.env.case_size["train"] > 1000

    class FakePolicy:
        def set_phase(self, _phase):
            pass

    class FakeRobot:
        def set_policy(self, _policy):
            pass

        def act(self, _state):
            return None

    class FakeEvalEnv:
        def __init__(self):
            self.scenarios = type("ScenarioInfo", (), {})()
            self.requested_cases = []
            self.global_time = 0.5

        def reset(self, phase, case_index=None):
            assert phase == "test"
            self.requested_cases.append(case_index)
            self.global_time = 0.5
            self.scenarios.last_case_id = "paper-test-%d" % case_index
            self.scenarios.last_case_seed = 1000 + case_index
            self.scenarios.last_case_family = (
                "static_block" if case_index % 4 == 3 else "circle_crossing")
            return SimpleNamespace(self_state=SimpleNamespace(
                gx=1.0, gy=0.0, px=0.0, py=0.0))

        def step(self, _action):
            return SimpleNamespace(self_state=SimpleNamespace(
                gx=1.0, gy=0.0, px=0.0, py=0.0)), 1., True, ReachGoal()

    fake = FakeEvalEnv()
    report = evaluate(fake, FakeRobot(), FakePolicy(), 3, phase="test", first_case=500)
    assert fake.requested_cases == [500, 501, 502]
    assert report["scenario_generation_seeds"] == [1500, 1501, 1502]
    assert report["scenario_family_counts"] == {"circle_crossing": 2, "static_block": 1}
    assert report["scenario_families"] == ["circle_crossing", "circle_crossing", "static_block"]
    assert report["successes"] == 3
    print("PASS 100 validation cases and two disjoint 500-case held-out banks")
    print("PASS held-out generation seeds 1000-1999; train seed range starts at 2000")
    print("PASS evaluator forwards exact held-out case indices and records scenario seeds")


if __name__ == "__main__":
    main()
