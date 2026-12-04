"""Adapter from upstream SARL Explorer to the real Gazebo worker interface."""
import math
import numpy as np
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import FullState, ObservableState, JointState
from crowd_sim.envs.utils.info import Collision, Danger, Nothing, ReachGoal, Timeout
from gazebo_sim.vector_env import PerWorld
from sarl_waffle.actions import twist_to_latent
from sarl_waffle.lookahead import sarl_swept_reward, swept_observed_clearance
from sarl_waffle.observation import joint_state


def policy_visible_clearance(metrics):
    """Return the closest physical clearance represented in SARL's state.

    SARL includes LiDAR-derived static proxies in its discomfort reward. Use
    Gazebo's swept physical wall/rectangle clearance as well as human clearance
    so the transition reward does not omit those same visible obstacles.
    """
    human = float(metrics.get("last_clearance", math.inf))
    static = float(metrics.get("last_static_clearance", math.inf))
    if math.isnan(human) or math.isnan(static):
        raise ValueError("Gazebo returned a NaN policy-visible clearance")
    return min(human, static)


class RobotProxy:
    """Present measured joint states directly to the upstream Explorer."""
    def __init__(self, time_step, v_pref):
        self.time_step = time_step
        self.v_pref = v_pref
        self.policy = None

    def set_policy(self, policy):
        self.policy = policy

    def act(self, state):
        return self.policy.predict(state)


class PaperGazebo:
    def __init__(self, config, args, device, root, scenarios, robot):
        self.cfg, self.args, self.robot = config, args, robot
        self.world = PerWorld(config, args, device, root, 0)
        self.scenarios = scenarios
        self.time_limit = config.env.time_limit
        self.time_step = config.env.time_step
        self.global_time = 0.
        self.case_size = {"val": 100, "test": 1000}
        self.current = None

    def reset(self, phase, case_index=None):
        case = self.scenarios.generate(phase, case=case_index)
        obs = self.world.reset(case)
        self.global_time = 0.
        raw, frame = self.world.scan
        pose = self.world.state["odom"]
        self.current = joint_state(obs, self.world.tracker, self.cfg.humans.radius,
                                   retain_predicted=True, max_range=self.cfg.robot.sensor_range,
                                   static_scan=(raw, frame['angle_min'], frame['angle_step'],
                                                frame['min'], frame['max']),
                                   scan_pose=pose, robot_radius=self.cfg.robot.radius,
                                   scan_offset=self.world.laser_offset())
        return self.current

    def _crowd_velocities(self):
        # Original paper pedestrians each run their own ORCA policy, observing
        # other humans but not the invisible robot.
        positions = np.asarray(self.world.state["humans"], dtype=float)
        velocities = np.asarray(self.world.human_velocity, dtype=float)
        result = []
        for i, h in enumerate(self.scenarios.env.humans):
            own = FullState(*positions[i], *velocities[i], h.radius, h.gx, h.gy, h.v_pref, 0.)
            others = [ObservableState(*positions[j], *velocities[j], other.radius)
                      for j, other in enumerate(self.scenarios.env.humans) if i != j]
            action = h.policy.predict(JointState(own, others))
            result.append((action.vx, action.vy))
        return result

    def step(self, action):
        v, w = float(action.v), float(action.r) / self.time_step
        latent = twist_to_latent(v,w,self.cfg.waffle_limits.max_linear,self.cfg.waffle_limits.max_angular)
        obs, _, _, metrics = self.world.step(latent, self._crowd_velocities())
        # Upstream checks the timeout at the start of the action, then checks
        # collision and success. Gazebo supplies swept physical clearance.
        if metrics["outcome"] == 2:
            reward, done, info = -.25, True, Collision()
        elif metrics["outcome"] == 1:
            reward, done, info = 1., True, ReachGoal()
        elif self.global_time + self.time_step >= self.time_limit:
            reward, done, info = 0., True, Timeout()
        elif policy_visible_clearance(metrics) < .2:
            d = policy_visible_clearance(metrics)
            reward, done, info = (d - .2) * .5 * self.time_step, False, Danger(d)
        else:
            reward, done, info = 0., False, Nothing()
        self.global_time += self.time_step
        self.current = joint_state(obs, self.world.tracker, self.cfg.humans.radius,
                                   retain_predicted=True, max_range=self.cfg.robot.sensor_range,
                                   static_scan=(self.world.scan[0], self.world.scan[1]['angle_min'],
                                                self.world.scan[1]['angle_step'],
                                                self.world.scan[1]['min'], self.world.scan[1]['max']),
                                   scan_pose=self.world.state['odom'], robot_radius=self.cfg.robot.radius,
                                   scan_offset=self.world.laser_offset())
        return self.current, reward, done, info

    def onestep_lookahead(self, action):
        # The real robot cannot query future pedestrian truth. Use tracked
        # velocities to make the required one-step observation prediction.
        policy = self.robot.policy
        own = policy.propagate(self.current.self_state, action)
        humans = [policy.propagate(h, ActionXY(h.vx,h.vy)) for h in self.current.human_states]
        clearance = swept_observed_clearance(
            self.current.self_state, action, self.current.human_states,
            self.time_step, self.world.gate_dt)
        reward = sarl_swept_reward(policy, self.scenarios.env.config, own, clearance)
        return humans, reward, False, Nothing()

    def close(self):
        self.world.close()
