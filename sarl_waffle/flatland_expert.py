"""Waffle-feasible imitation labels for non-reciprocal Flatland pedestrians.

Arena Tween2 pedestrians follow prescribed paths and do not share ORCA's
reciprocal avoidance responsibility. This expert evaluates the same bounded
unicycle action lattice as SARL against constant-velocity forecasts from the
observed tracks. It deliberately uses no simulator truth or future waypoints.
"""
import math

from crowd_sim.envs.utils.action import ActionRot
from sarl_waffle.actions import candidate_twists, predict_pose
from sarl_waffle.static_scan_route import next_waypoint


class FlatlandScriptedCrowdExpert:
    """Short-horizon, non-reciprocal expert for Arena's scripted crowd."""

    def __init__(self, max_linear, max_angular, dt, horizon=2.0,
                 safety_space=0.15, sample_dt=0.1):
        values = (max_linear, max_angular, dt, horizon, safety_space, sample_dt)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("expert parameters must be finite")
        if min(max_linear, max_angular, dt, horizon, sample_dt) <= 0 or safety_space < 0:
            raise ValueError("expert limits and horizons must be positive")
        self.max_linear = float(max_linear)
        self.max_angular = float(max_angular)
        self.time_step = float(dt)
        self.horizon = float(horizon)
        self.safety_space = float(safety_space)
        self.sample_dt = float(sample_dt)
        self.kinematics = "unicycle"
        self.trainable = False
        self.last_state = None

    def set_phase(self, _phase):
        pass

    def predict(self, state):
        own = state.self_state
        self.last_state = state
        if math.hypot(own.gx - own.px, own.gy - own.py) < own.radius:
            return ActionRot(0.0, 0.0)

        actions = candidate_twists(self.max_linear, self.max_angular)
        waypoint = next_waypoint(own, state.human_states)
        goal_x, goal_y = waypoint
        steps = max(1, int(math.ceil(self.horizon / self.sample_dt)))
        dt = self.horizon / steps
        forecasts = [(h.px, h.py, h.vx, h.vy, h.radius) for h in state.human_states]
        scored = []
        for speed, angular in actions:
            min_gap = float("inf")
            safe = True
            for index in range(1, steps + 1):
                t = index * dt
                x, y, _ = predict_pose(own.px, own.py, own.theta, speed, angular, t)
                for hx, hy, hvx, hvy, radius in forecasts:
                    gap = math.hypot(x - (hx + hvx * t), y - (hy + hvy * t)) - own.radius - radius
                    min_gap = min(min_gap, gap)
                    if gap < self.safety_space:
                        safe = False
            x, y, _ = predict_pose(own.px, own.py, own.theta, speed, angular, self.horizon)
            progress = math.hypot(goal_x - own.px, goal_y - own.py) - math.hypot(goal_x - x, goal_y - y)
            # Prefer goal progress among safe candidates. If none is safe,
            # maximize predicted clearance first, then goal progress.
            score = ((1, progress, min_gap, -abs(angular), speed) if safe else
                     (0, min_gap, progress, -abs(angular), speed))
            scored.append((score, speed, angular))

        _, speed, angular = max(scored, key=lambda item: item[0])
        return ActionRot(float(speed), float(angular * self.time_step))
