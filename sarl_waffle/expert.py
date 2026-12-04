"""Project the original ORCA expert velocity onto Waffle drive commands."""
import math
from crowd_sim.envs.policy.orca import ORCA
from crowd_sim.envs.utils.action import ActionRot
from crowd_sim.envs.utils.state import FullState, JointState
from sarl_waffle.static_scan_route import next_waypoint


def project_velocity(vx, vy, theta, max_linear, max_angular, dt):
    """Turn toward the ORCA velocity, slowing while the base is misaligned."""
    if not all(math.isfinite(x) for x in (vx, vy, theta, max_linear, max_angular, dt)):
        raise ValueError("non-finite command")
    if min(max_linear, max_angular, dt) <= 0:
        raise ValueError("limits and time step must be positive")
    speed = min(math.hypot(vx, vy), max_linear)
    if speed < 1e-9:
        return ActionRot(0., 0.)
    error = math.atan2(math.sin(math.atan2(vy, vx) - theta),
                       math.cos(math.atan2(vy, vx) - theta))
    w = max(-max_angular, min(max_angular, error / dt))
    v = speed * max(0., math.cos(error))
    return ActionRot(v, w * dt)


class WaffleORCA:
    """Original ORCA policy with a nonholonomic output projection."""
    def __init__(self, max_linear, max_angular, dt, safety_space=.15):
        self.expert = ORCA()
        self.expert.time_step = dt
        self.expert.safety_space = safety_space
        self.max_linear, self.max_angular, self.time_step = max_linear, max_angular, dt
        self.kinematics = "unicycle"
        self.last_state = None

    def set_phase(self, phase):
        self.expert.set_phase(phase)

    def predict(self, state):
        own = state.self_state
        waypoint = next_waypoint(own, state.human_states)
        guided_own = FullState(own.px, own.py, own.vx, own.vy, own.radius,
                               waypoint[0], waypoint[1], own.v_pref, own.theta)
        # Scan proxies guide the route planner above. Feeding 30+ stationary
        # wall returns to reciprocal ORCA makes a wall look like a dense crowd
        # and can trap the unicycle in rotation. ORCA remains responsible for
        # detected pedestrians; the route planner handles static geometry.
        dynamic_people = [actor for actor in state.human_states
                          if float(actor.radius) > 0.05]
        velocity = self.expert.predict(JointState(guided_own, dynamic_people))
        self.last_state = state
        return project_velocity(velocity.vx, velocity.vy, own.theta,
                                self.max_linear, self.max_angular, self.time_step)
