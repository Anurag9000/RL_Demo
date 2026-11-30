"""Project the original ORCA expert velocity onto Waffle drive commands."""
import math
from crowd_sim.envs.policy.orca import ORCA
from crowd_sim.envs.utils.action import ActionRot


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
        velocity = self.expert.predict(state)
        self.last_state = state
        return project_velocity(velocity.vx, velocity.vy, state.self_state.theta,
                                self.max_linear, self.max_angular, self.time_step)
