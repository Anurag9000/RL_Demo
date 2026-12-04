"""Observation-only swept reward helpers shared by SARL simulator adapters."""
import math

from sarl_waffle.motion import predict_pose


def swept_observed_clearance(own, action, actors, time_step, sample_dt):
    """Minimum synchronized surface clearance along an ideal unicycle arc.

    Actors are only those already present in the policy-visible state. Their
    centers are linearly extrapolated at constant observed velocity. Sampling
    the robot arc at the backend's integration/gating interval prevents an
    endpoint-only reward from missing a transient crossing.
    """
    if not math.isfinite(time_step) or not math.isfinite(sample_dt) or time_step <= 0 or sample_dt <= 0:
        raise ValueError("lookahead and sample intervals must be positive and finite")
    intervals = max(1, int(math.ceil(time_step / sample_dt)))
    angular = float(action.r) / float(time_step)
    robot_path = [(float(own.px), float(own.py))]
    for index in range(1, intervals + 1):
        t = time_step * index / intervals
        x, y, _ = predict_pose(own.px, own.py, own.theta, action.v, angular, t)
        robot_path.append((x, y))

    min_clearance = math.inf
    for actor in actors:
        for index in range(1, intervals + 1):
            t0 = time_step * (index - 1) / intervals
            t1 = time_step * index / intervals
            rx0, ry0 = robot_path[index - 1]
            rx1, ry1 = robot_path[index]
            ax0 = float(actor.px) + float(actor.vx) * t0
            ay0 = float(actor.py) + float(actor.vy) * t0
            ax1 = float(actor.px) + float(actor.vx) * t1
            ay1 = float(actor.py) + float(actor.vy) * t1
            start_x, start_y = rx0 - ax0, ry0 - ay0
            end_x, end_y = rx1 - ax1, ry1 - ay1
            dx, dy = end_x - start_x, end_y - start_y
            denom = dx * dx + dy * dy
            fraction = 0. if denom == 0 else max(0., min(1.,
                -(start_x * dx + start_y * dy) / denom))
            center_distance = math.hypot(start_x + fraction * dx,
                                         start_y + fraction * dy)
            min_clearance = min(min_clearance,
                                center_distance - float(own.radius) - float(actor.radius))
    return min_clearance


def sarl_swept_reward(policy, reward_config, own, min_clearance):
    """Keep SARL collision/goal/discomfort ordering with swept clearance."""
    if min_clearance < 0:
        return reward_config.getfloat("reward", "collision_penalty")
    if math.hypot(own.px - own.gx, own.py - own.gy) < own.radius:
        return reward_config.getfloat("reward", "success_reward")
    discomfort = reward_config.getfloat("reward", "discomfort_dist")
    if min_clearance < discomfort:
        factor = reward_config.getfloat("reward", "discomfort_penalty_factor")
        return (min_clearance - discomfort) * factor * policy.time_step
    return 0.
