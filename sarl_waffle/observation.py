"""Map Waffle odometry and tracked detections to original SARL state types."""
import numpy as np
from crowd_sim.envs.utils.state import FullState, ObservableState, JointState


def joint_state(obs, tracker, human_radius=.3, retain_predicted=False, max_range=None):
    """Build state from policy-visible measurements, never simulator truth.

    Tracker slots are retained only when the current observation marks them
    visible. The tracker stores positions and velocities in world coordinates.
    """
    robot = np.asarray(obs["robot_node"], dtype=float).reshape(7)
    velocity = np.asarray(obs["temporal_edges"], dtype=float).reshape(2)
    visible = np.asarray(obs["visible_masks"], dtype=bool).reshape(-1)
    tracks = np.asarray(tracker.state, dtype=float)
    if retain_predicted and tracker.stamp is not None:
        active = np.isfinite(tracker.last) & ((tracker.stamp - tracker.last) <= tracker.expiry)
        if max_range is not None:
            active &= np.linalg.norm(tracks[:, :2] - robot[:2], axis=1) <= max_range
        visible = visible | active
    if tracks.shape != (len(visible), 4) or not np.isfinite(robot).all() or not np.isfinite(velocity).all():
        raise ValueError("invalid Waffle observation")
    if not np.isfinite(tracks[visible]).all() or not np.isfinite(human_radius) or human_radius <= 0:
        raise ValueError("invalid visible track")
    x,y,r,gx,gy,v_pref,theta = map(float, robot)
    own = FullState(x,y,*map(float,velocity),r,gx,gy,v_pref,theta)
    people = [ObservableState(*map(float, row),float(human_radius)) for row in tracks[visible]]
    return JointState(own,people)
