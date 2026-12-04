"""Regressions for candidate-path clearance in the Gazebo SARL adapter."""
import sys
from pathlib import Path
from types import SimpleNamespace as State

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/sarl"))
sys.path.insert(0, str(ROOT))

from sarl_waffle.gazebo_env import sarl_swept_reward, swept_observed_clearance


class RewardConfig:
    values = {
        "collision_penalty": -0.25,
        "success_reward": 1.0,
        "discomfort_dist": 0.2,
        "discomfort_penalty_factor": 0.5,
    }

    def getfloat(self, section, option):
        assert section == "reward"
        return self.values[option]


def test_swept_lookahead_detects_crossing_hidden_by_clear_endpoint():
    own = State(px=0.0, py=0.0, theta=0.0, radius=0.2, gx=5.0, gy=0.0)
    human = State(px=0.2, py=-1.0, vx=0.0, vy=4.0, radius=0.3)
    stationary = State(v=0.0, r=0.0)

    clearance = swept_observed_clearance(own, stationary, [human], 0.5, 0.05)
    endpoint_clearance = ((0.2**2 + 1.0**2) ** 0.5) - own.radius - human.radius

    assert endpoint_clearance > 0.2
    assert clearance < 0.0
    assert sarl_swept_reward(State(time_step=0.5), RewardConfig(), own,
                            clearance) == -0.25


def test_swept_clearance_keeps_discomfort_and_goal_reward_order():
    own = State(px=0.0, py=0.0, theta=0.0, radius=0.2, gx=5.0, gy=0.0)
    far = State(px=2.0, py=0.0, vx=0.0, vy=0.0, radius=0.3)
    stationary = State(v=0.0, r=0.0)
    clearance = swept_observed_clearance(own, stationary, [far], 0.5, 0.05)

    assert abs(clearance - 1.5) < 1e-12
    assert sarl_swept_reward(State(time_step=0.5), RewardConfig(), own,
                            clearance) == 0.0
    near_goal = State(px=0.0, py=0.0, gx=0.1, gy=0.0, radius=0.2)
    assert sarl_swept_reward(State(time_step=0.5), RewardConfig(), near_goal,
                            0.1) == 1.0


def test_swept_lookahead_rejects_invalid_intervals():
    own = State(px=0.0, py=0.0, theta=0.0, radius=0.2, gx=1.0, gy=0.0)
    stationary = State(v=0.0, r=0.0)
    try:
        swept_observed_clearance(own, stationary, [], 0.5, 0.0)
    except ValueError as exc:
        assert "intervals must be positive" in str(exc)
    else:
        raise AssertionError("zero sample interval was accepted")
