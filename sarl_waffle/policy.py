"""Adapt original SARL action enumeration and prediction to Waffle twists.

Run with third_party/sarl before the repository root on PYTHONPATH: the
original project and this repository both use the crowd_nav package name.
"""
import math
from crowd_nav.policy.sarl import SARL
from crowd_sim.envs.utils.action import ActionRot
from crowd_sim.envs.utils.state import FullState
from sarl_waffle.actions import candidate_twists, predict_pose, twist_to_latent


class WaffleSARL(SARL):
    """Original network, reward lookahead and value selection with drive limits."""
    def __init__(self, max_linear, max_angular, dt):
        super().__init__()
        if dt <= 0:
            raise ValueError("policy interval must be positive")
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.time_step = float(dt)

    def build_action_space(self, v_pref):
        # ActionRot.r is an angle increment, not angular velocity.
        self.action_space = [ActionRot(v, w * self.time_step) for v, w in
                             candidate_twists(self.max_linear, self.max_angular,
                                              self.speed_samples, self.rotation_samples)]

    def propagate(self, state, action):
        if not isinstance(state, FullState):
            return super().propagate(state, action)
        w = action.r / self.time_step
        x, y, theta = predict_pose(state.px, state.py, state.theta, action.v, w, self.time_step)
        return FullState(x, y, action.v * math.cos(theta), action.v * math.sin(theta),
                         state.radius, state.gx, state.gy, state.v_pref, theta)

    def native_latent(self, action):
        return twist_to_latent(action.v, action.r / self.time_step,
                               self.max_linear, self.max_angular)
