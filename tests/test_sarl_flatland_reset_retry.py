"""Exercise fail-closed Flatland reset retries without a ROS launch."""
import sys
from pathlib import Path
from types import SimpleNamespace as N
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "sarl"))
sys.path.insert(0, str(ROOT))

from sarl_waffle.arena_flatland_env import (
    PaperArenaFlatland,
    validate_post_reset_scan,
)


class FakeScenarios:
    def __init__(self):
        self.calls = []
        self.last_case_id = None

    def generate(self, phase, case=None):
        self.calls.append((phase, case))
        index = 4 if case is None else case
        self.last_case_id = f"paper-{phase}-{index}"
        return {"id": self.last_case_id, "robot_goal": [2., 0.]}


class FlatlandResetRetryTests(unittest.TestCase):
    def test_post_reset_scan_must_strictly_advance_past_pre_reset_stamp(self):
        self.assertIsNone(validate_post_reset_scan(10.01, 10.0))
        with self.assertRaisesRegex(ValueError, "reset boundary"):
            validate_post_reset_scan(10.0, 10.0)
        with self.assertRaisesRegex(ValueError, "reset boundary"):
            validate_post_reset_scan(9.99, 10.0)

    def make_adapter(self, observation_side_effect):
        adapter = PaperArenaFlatland.__new__(PaperArenaFlatland)
        adapter.scenarios = FakeScenarios()
        adapter.engine = None
        adapter.track_slots = 5
        adapter.cfg = N(robot=N(radius=.208))
        adapter.Pose2D = lambda x, y, theta: N(x=x, y=y, theta=theta)
        collector = N(
            _first_sync_obs=True,
            _scan=N(ranges=[1.]),
            _robot_pose=N(x=0., y=0., theta=0.),
            _subgoal=None,
            call_service_takeSimStep=lambda *_args, **_kwargs: None,
        )
        adapter.env = N(observation_collector=collector, reset=lambda: None)
        adapter.last_sensor_summary = {}
        adapter._observe = Mock(side_effect=observation_side_effect)
        return adapter

    def test_stale_reset_retries_same_case_and_returns_only_valid_state(self):
        state = object()
        adapter = self.make_adapter([
            RuntimeError("Arena observation failed sensor freshness validation"),
            state,
        ])
        self.assertIs(adapter.reset("val"), state)
        self.assertEqual(adapter.scenarios.calls, [("val", None), ("val", 4)])
        self.assertEqual(adapter.last_reset_sensor_retries, 1)
        self.assertEqual(adapter.last_sensor_summary["reset_sensor_retry_count"], 1)
        self.assertFalse(adapter._initial_outcome)

    def test_non_freshness_errors_fail_without_retry(self):
        adapter = self.make_adapter([RuntimeError("detector capacity exceeded")])
        with self.assertRaisesRegex(RuntimeError, "detector capacity"):
            adapter.reset("val")
        self.assertEqual(adapter._observe.call_count, 1)
        self.assertEqual(adapter.scenarios.calls, [("val", None)])

    def test_three_stale_resets_fail_closed(self):
        adapter = self.make_adapter([
            RuntimeError("sensor freshness validation") for _ in range(3)
        ])
        with self.assertRaisesRegex(RuntimeError, "sensor freshness validation"):
            adapter.reset("val")
        self.assertEqual(adapter._observe.call_count, 3)
        self.assertEqual(adapter.scenarios.calls,
                         [("val", None), ("val", 4), ("val", 4)])
        self.assertEqual(adapter.last_reset_sensor_retries, 2)


if __name__ == "__main__":
    unittest.main()
