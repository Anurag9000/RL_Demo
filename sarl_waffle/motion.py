"""Small standard-library-only differential-drive pose integration."""
import math


def predict_pose(x, y, theta, v, w, dt):
    """Integrate an ideal constant differential-drive twist over ``dt``."""
    if not all(math.isfinite(a) for a in (x, y, theta, v, w, dt)) or dt <= 0:
        raise ValueError("invalid pose, command or timestep")
    end = theta + w * dt
    if abs(w) < 1e-10:
        return x + v * dt * math.cos(theta), y + v * dt * math.sin(theta), end
    return (x + v / w * (math.sin(end) - math.sin(theta)),
            y - v / w * (math.cos(end) - math.cos(theta)), end)
