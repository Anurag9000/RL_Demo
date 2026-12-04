import math
import sys
from pathlib import Path
from types import SimpleNamespace as N

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/sarl"))
sys.path.insert(0, str(ROOT))

from sarl_waffle.flatland_expert import FlatlandScriptedCrowdExpert


def state(humans=(), goal=(0., 4.), theta=math.pi / 2):
    own = N(px=0., py=0., vx=0., vy=0., radius=.208,
            gx=goal[0], gy=goal[1], v_pref=.2, theta=theta)
    return N(self_state=own, human_states=list(humans))


def test_clear_path_progress_and_limits():
    expert = FlatlandScriptedCrowdExpert(.2, 1.82, .5)
    action = expert.predict(state())
    assert 0.0 < action.v <= .2
    assert abs(action.r / .5) <= 1.82
    assert action.v > .19


def test_scripted_human_is_treated_as_nonreciprocal_obstacle():
    expert = FlatlandScriptedCrowdExpert(.2, 1.82, .5, horizon=2., safety_space=.15)
    human = N(px=0., py=.72, vx=0., vy=0., radius=.3)
    action = expert.predict(state([human]))
    # A straight .2 m/s command would violate the requested 15 cm surface
    # reserve during the forecast. The selected Waffle command must turn/stop.
    assert action.v < .2 or abs(action.r) > 1e-6
    assert 0.0 <= action.v <= .2
    assert abs(action.r / .5) <= 1.82


def test_moving_human_velocity_changes_selected_command():
    expert = FlatlandScriptedCrowdExpert(.2, 1.82, .5, horizon=2., safety_space=.15)
    stationary = N(px=.8, py=0., vx=0., vy=0., radius=.3)
    approaching = N(px=.8, py=0., vx=-.2, vy=0., radius=.3)
    a = expert.predict(state([stationary], goal=(2., 0.), theta=0.))
    b = expert.predict(state([approaching], goal=(2., 0.), theta=0.))
    assert (abs(a.v-b.v) > 1e-6) or (abs(a.r-b.r) > 1e-6)


if __name__ == "__main__":
    test_clear_path_progress_and_limits()
    test_scripted_human_is_treated_as_nonreciprocal_obstacle()
    test_moving_human_velocity_changes_selected_command()
    print("PASS Flatland scripted-crowd expert safety/progress/velocity tests")
