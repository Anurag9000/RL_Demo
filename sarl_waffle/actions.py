"""Differential-drive commands and their ideal one-step prediction."""
import math
import numpy as np


def candidate_twists(max_linear, max_angular, speed_samples=5, rotation_samples=16):
    if not (math.isfinite(max_linear) and math.isfinite(max_angular) and max_linear > 0 and max_angular > 0):
        raise ValueError("drive limits must be positive and finite")
    if speed_samples < 1 or rotation_samples < 2:
        raise ValueError("invalid action sampling dimensions")
    speeds = [(math.exp((i + 1) / speed_samples) - 1) / (math.e - 1) * max_linear
              for i in range(speed_samples)]
    rates = np.linspace(-max_angular, max_angular, rotation_samples)
    return [(0., 0.)] + [(v, float(w)) for w in rates for v in speeds] + [(0., float(w)) for w in rates]


def twist_to_latent(v, w, max_linear, max_angular):
    """Invert native_twist, including its forward-only mapping."""
    if not all(math.isfinite(x) for x in (v, w, max_linear, max_angular)):
        raise ValueError("non-finite command")
    if max_linear <= 0 or max_angular <= 0 or not 0 <= v <= max_linear or abs(w) > max_angular:
        raise ValueError("command exceeds Waffle limits")
    cap = 1 - 1e-6
    return (math.atanh(min(v / max_linear, cap)), math.atanh(max(-cap, min(w / max_angular, cap))))


def predict_pose(x, y, theta, v, w, dt):
    """Integrate an ideal constant differential-drive twist over dt."""
    if not all(math.isfinite(a) for a in (x, y, theta, v, w, dt)) or dt <= 0:
        raise ValueError("invalid pose, command or timestep")
    end = theta + w * dt
    if abs(w) < 1e-10:
        return x + v * dt * math.cos(theta), y + v * dt * math.sin(theta), end
    return x + v / w * (math.sin(end) - math.sin(theta)), y - v / w * (math.cos(end) - math.cos(theta)), end
