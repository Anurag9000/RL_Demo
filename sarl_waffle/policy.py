"""Adapt original SARL action enumeration and prediction to Waffle twists.

Run with third_party/sarl before the repository root on PYTHONPATH: the
original project and this repository both use the crowd_nav package name.
"""
import math
import numpy as np
import torch
from crowd_nav.policy.sarl import SARL
from crowd_sim.envs.utils.action import ActionRot
from crowd_sim.envs.utils.state import FullState, ObservableState
from crowd_sim.envs.utils.action import ActionXY
from sarl_waffle.masked_value import ObservedValue
from sarl_waffle.actions import candidate_twists, predict_pose, twist_to_latent


class WaffleSARL(SARL):
    """Original network, reward lookahead and value selection with drive limits."""
    def __init__(self, max_linear, max_angular, dt, max_humans=5):
        super().__init__()
        if dt <= 0:
            raise ValueError("policy interval must be positive")
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.time_step = float(dt)
        self.max_humans = int(max_humans)
        if self.max_humans < 1:
            raise ValueError("max_humans must be positive")

    def configure(self, config):
        super().configure(config)
        self.model = ObservedValue(self.model)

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

    def transform(self, state):
        return self._encode(state.self_state, state.human_states)

    def _encode(self, own, humans):
        if len(humans) > self.max_humans:
            raise ValueError("observed people exceed replay capacity")
        # The radius sentinel never reaches the original attention network.
        pad = ObservableState(own.px, own.py, 0., 0., -1.)
        padded = list(humans) + [pad] * (self.max_humans - len(humans))
        rows = torch.tensor([own + person for person in padded], dtype=torch.float32,
                            device=self.device)
        rotated = self.rotate(rows)
        if self.with_om:
            width = self.cell_num ** 2 * self.om_channel_size
            maps = rotated.new_zeros((self.max_humans, width))
            if len(humans) > 1:
                maps[:len(humans)] = self.build_occupancy_maps(humans).to(self.device)
            rotated = torch.cat((rotated, maps), dim=1)
        return rotated

    def predict(self, state):
        if self.phase is None or self.device is None:
            raise AttributeError("phase and device must be set")
        if self.phase == "train" and self.epsilon is None:
            raise AttributeError("training epsilon must be set")
        if self.reach_destination(state):
            return ActionRot(0., 0.)
        if self.action_space is None:
            self.build_action_space(state.self_state.v_pref)
        if self.phase == "train" and np.random.random() < self.epsilon:
            best = self.action_space[np.random.choice(len(self.action_space))]
        else:
            best_value = float("-inf")
            best = None
            self.action_values = []
            for action in self.action_space:
                own = self.propagate(state.self_state, action)
                if self.query_env:
                    humans, reward, done, info = self.env.onestep_lookahead(action)
                else:
                    humans = [self.propagate(h, ActionXY(h.vx, h.vy)) for h in state.human_states]
                    reward = self.compute_reward(own, humans)
                encoded = self._encode(own, humans).unsqueeze(0)
                with torch.no_grad():
                    value = reward + pow(self.gamma, self.time_step * state.self_state.v_pref) * self.model(encoded).item()
                self.action_values.append(value)
                if value > best_value:
                    best, best_value = action, value
            if best is None:
                raise ValueError("no finite SARL action value")
        if self.phase == "train":
            self.last_state = self.transform(state)
        return best

    def native_latent(self, action):
        return twist_to_latent(action.v, action.r / self.time_step,
                               self.max_linear, self.max_angular)
