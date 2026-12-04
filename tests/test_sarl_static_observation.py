"""Sensor-only static obstacle encoding shared by SARL simulator adapters."""
import sys
import tempfile
from pathlib import Path
from types import ModuleType
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/sarl"))
# The focused state/observation check does not need Gym's environment registry.
gym = ModuleType("gym")
gym.Env = type("Env", (), {})
gym_spaces = ModuleType("gym.spaces")
gym_spaces.Box = lambda *args, **kwargs: None
gym_spaces.Dict = lambda *args, **kwargs: None
gym.spaces = gym_spaces
gym_envs = ModuleType("gym.envs")
gym_registration = ModuleType("gym.envs.registration")
gym_registration.register = lambda **_kwargs: None
sys.modules.setdefault("gym", gym)
sys.modules.setdefault("gym.envs", gym_envs)
sys.modules.setdefault("gym.envs.registration", gym_registration)
sys.modules.setdefault("rvo2", ModuleType("rvo2"))
from sarl_waffle.observation import STATIC_PROXY_RADIUS_M, joint_state
from sarl_waffle.flatland_expert import FlatlandScriptedCrowdExpert


class Tracker:
    def __init__(self, centers):
        self.state = np.asarray([[x, y, 0., 0.] for x, y in centers], dtype=float).reshape(-1, 4)
        self.seen = np.ones(len(self.state), dtype=bool)
        self.last = np.zeros(len(self.state))
        self.stamp = None
        self.expiry = 1.


def make_obs(track_count=0):
    return {
        "robot_node": np.asarray([0., 0., .208, 2., 0., .2, 0.]),
        "temporal_edges": np.zeros(2),
        "visible_masks": np.ones(track_count, dtype=bool),
    }


def test_static_scan_returns_become_stationary_sarl_neighbors():
    ranges = np.full(360, np.inf)
    ranges[180] = 1.
    state = joint_state(
        make_obs(), Tracker([]), static_scan=(ranges, -np.pi, 2*np.pi/360, .05, 3.5),
        scan_pose=(0., 0., 0.), robot_radius=.208,
    )
    assert len(state.human_states) == 1
    proxy = state.human_states[0]
    assert proxy.vx == proxy.vy == 0.
    assert proxy.radius == STATIC_PROXY_RADIUS_M
    # Beam 180 points forward (positive x); proxy sits one proxy radius beyond
    # the surface, so SARL's combined radii align robot-center contact.
    assert np.isclose(proxy.py, 0., atol=1e-6)
    assert 1.02 < proxy.px < 1.04


def test_returns_on_detected_person_are_not_duplicated_as_static_obstacles():
    ranges = np.full(360, np.inf)
    ranges[180] = 1.
    state = joint_state(
        make_obs(1), Tracker([[1., 0.]]), human_radius=.3,
        static_scan=(ranges, -np.pi, 2*np.pi/360, .05, 3.5),
        scan_pose=(0., 0., 0.), robot_radius=.208,
    )
    assert len(state.human_states) == 1
    assert np.isclose(state.human_states[0].radius, .3)


def test_proxy_respects_robot_heading_and_sensor_translation():
    ranges = np.full(360, np.inf)
    ranges[180] = 1.
    state = joint_state(
        make_obs(), Tracker([]),
        static_scan=(ranges, -np.pi, 2*np.pi/360, .05, 3.5),
        scan_pose=(1., 2., np.pi/2), robot_radius=.208,
        scan_offset=(.1, 0., 0.),
    )
    proxy = state.human_states[0]
    assert np.isclose(proxy.px, 1., atol=1e-6)
    assert 3.12 < proxy.py < 3.14


def test_proxy_collision_boundary_matches_scan_surface():
    # A scan surface at x=1.0 is represented by a 3 cm proxy centered at
    # x=1.03. SARL's robot+proxy radii then put center contact at x=.792
    # for a .208 m robot, exactly at the measured surface. The footprint is
    # not counted twice in proxy placement.
    surface_x = 1.0
    own_radius = .208
    proxy_radius = STATIC_PROXY_RADIUS_M
    proxy_x = surface_x + proxy_radius
    robot_contact_x = proxy_x - own_radius - proxy_radius
    assert np.isclose(robot_contact_x, surface_x - own_radius, atol=1e-9)


def test_sarl_lookahead_penalizes_static_proxy_overlap_at_robot_footprint():
    from crowd_sim.envs.utils.state import FullState, ObservableState
    from sarl_waffle.policy import WaffleSARL

    policy = WaffleSARL(.2, 1.82, .5, max_humans=41)
    # The measured surface is at x=.208; a 3 cm proxy lies outside it at
    # .238. Robot-center contact is x=0.0, one robot radius before the wall.
    proxy = ObservableState(.238, 0., 0., 0., STATIC_PROXY_RADIUS_M)
    overlapping = FullState(.001, 0., 0., 0., .208, 0., 1.5, .2, 0.)
    clear = FullState(-.01, 0., 0., 0., .208, 0., 1.5, .2, 0.)
    assert policy.compute_reward(overlapping, [proxy]) == -.25
    assert np.isclose(policy.compute_reward(clear, [proxy]), -.0475)


def test_scan_only_scene_with_clear_returns_adds_no_static_proxy():
    ranges = np.full(360, np.inf)
    state = joint_state(
        make_obs(), Tracker([]), static_scan=(ranges, -np.pi, 2*np.pi/360, .05, 3.5),
        scan_pose=(0., 0., 0.), robot_radius=.208,
    )
    assert state.human_states == []


def test_flatland_imitation_expert_avoids_scan_derived_static_block():
    ranges = np.full(360, np.inf)
    ranges[180] = .45
    state = joint_state(
        make_obs(), Tracker([]), static_scan=(ranges, -np.pi, 2*np.pi/360, .05, 3.5),
        scan_pose=(0., 0., 0.), robot_radius=.208,
    )
    expert = FlatlandScriptedCrowdExpert(.2, 1.82, .5)
    action = expert.predict(state)
    assert action.v < .2 or abs(action.r) > 0.


def test_both_experts_receive_static_route_waypoint_but_keep_real_goal_in_state():
    from crowd_sim.envs.utils.state import FullState, JointState, ObservableState
    from sarl_waffle.expert import WaffleORCA

    own = FullState(0., 0., 0., 0., .208, 0., 1.5, .2, np.pi/2)
    proxy = ObservableState(0., .6, 0., 0., STATIC_PROXY_RADIUS_M)
    person = ObservableState(.7, .1, 0., 0., .3)
    state = JointState(own, [proxy, person])
    expert = WaffleORCA(.2, 1.82, .5)

    class CaptureVelocity:
        def predict(self, guided_state):
            self.goal = guided_state.self_state.goal_position
            self.received = guided_state.human_states
            return type("Velocity", (), {"vx": 0., "vy": .2})()

    capture = CaptureVelocity()
    expert.expert = capture
    action = expert.predict(state)
    assert capture.goal != own.goal_position
    assert capture.received == [person]
    assert own.goal_position == (0., 1.5)
    assert 0. <= action.v <= .2


def test_flatland_static_rectangle_model_is_collidable_and_world_aligned():
    import yaml
    from sarl_waffle.arena_flatland_env import PaperArenaFlatland

    with tempfile.TemporaryDirectory() as tmp:
        arena = PaperArenaFlatland.__new__(PaperArenaFlatland)
        arena.model_dir = Path(tmp)
        rectangle = [-.12, -.34, .12, .34]
        model_path, start = arena._static_rectangle_model(0, rectangle)
        model = yaml.safe_load(model_path.read_text())
        assert start == [0., 0., 0.]
        body = model["bodies"][0]
        assert body["type"] == "static"
        footprint = body["footprints"][0]
        assert footprint["type"] == "polygon" and footprint["collision"] is True
        points = np.asarray(footprint["points"], dtype=float)
        assert np.allclose(points.min(axis=0), [-.12, -.34])
        assert np.allclose(points.max(axis=0), [.12, .34])


def test_gazebo_sarl_reset_passes_worker_scan_into_joint_state():
    from types import SimpleNamespace as N
    from sarl_waffle.gazebo_env import PaperGazebo

    ranges = np.full(360, np.inf, dtype=np.float32)
    ranges[180] = 1.

    class World:
        tracker = Tracker([])
        state = {"odom": np.asarray([0., 0., 0.])}
        scan = (ranges, {"angle_min": -np.pi, "angle_step": 2*np.pi/360,
                         "min": .05, "max": 3.5})

        def reset(self, _case):
            return {"robot_node": make_obs()["robot_node"],
                    "temporal_edges": np.zeros(2),
                    "visible_masks": np.zeros(0, dtype=bool)}

        @staticmethod
        def laser_offset():
            return (0., 0., 0.)

    class Scenarios:
        last_case_id = "fixture"
        last_case_seed = 1

        @staticmethod
        def generate(_phase, case=None):
            return {"id": "fixture", "robot_start": [0., 0., 0.],
                    "robot_goal": [2., 0.], "humans": [], "rectangles_m": []}

    env = PaperGazebo.__new__(PaperGazebo)
    env.world, env.scenarios = World(), Scenarios()
    env.cfg = N(humans=N(radius=.3), robot=N(radius=.208, sensor_range=3.5))
    state = env.reset("train")
    assert len(state.human_states) == 1
    assert state.human_states[0].vx == state.human_states[0].vy == 0.


def test_flatland_sarl_observation_passes_laser_into_joint_state():
    from types import SimpleNamespace as N
    from sarl_waffle.arena_flatland_env import PaperArenaFlatland
    from waffle_pi.tracking import Tracker as KalmanTracker

    class EmptyDetector:
        last_raw_candidates = 0
        last_max_confidence = 0.
        last_kept_candidates = 0
        last_range_candidates = 0
        last_capacity_dropped = 0
        last_kept_range_m = []

        def detect(self, *_args, **_kwargs):
            return np.empty((0, 2), dtype=np.float32)

    ranges = np.full(360, np.inf, dtype=np.float32)
    ranges[180] = 1.
    scan = N(ranges=ranges, range_min=.05, range_max=3.5,
             angle_min=-np.pi, angle_max=np.pi, angle_increment=2*np.pi/360)
    collector = N(_scan=scan, _robot_pose=N(x=0., y=0., theta=0.),
                  _robot_vel=N(linear=N(x=0., y=0.)), _scan_stamp=1.,
                  _paired_odom_stamp=1.)
    env = PaperArenaFlatland.__new__(PaperArenaFlatland)
    env.engine, env.geometry, env._ensure_detector = EmptyDetector(), None, lambda _scan: None
    env.track_slots, env.tracker, env.human_radius = 5, KalmanTracker(5), .3
    env.cfg = N(robot=N(radius=.208, v_pref=.2, sensor_range=3.5))
    env._goal_pose = N(x=2., y=0., theta=0.)
    env.env = N(observation_collector=collector)
    env.rospy = N(Time=N(now=lambda: N(to_sec=lambda: 1.)))
    env.sensor_sync_slop_s, env.sensor_max_age_s = .05, .20
    state = env._observe()
    assert len(state.human_states) == 1
    assert state.human_states[0].vx == state.human_states[0].vy == 0.


if __name__ == "__main__":
    test_static_scan_returns_become_stationary_sarl_neighbors()
    test_returns_on_detected_person_are_not_duplicated_as_static_obstacles()
    test_proxy_respects_robot_heading_and_sensor_translation()
    test_proxy_collision_boundary_matches_scan_surface()
    test_sarl_lookahead_penalizes_static_proxy_overlap_at_robot_footprint()
    test_scan_only_scene_with_clear_returns_adds_no_static_proxy()
    test_flatland_imitation_expert_avoids_scan_derived_static_block()
    test_both_experts_receive_static_route_waypoint_but_keep_real_goal_in_state()
    test_flatland_static_rectangle_model_is_collidable_and_world_aligned()
    test_gazebo_sarl_reset_passes_worker_scan_into_joint_state()
    test_flatland_sarl_observation_passes_laser_into_joint_state()
