"""Map Waffle sensors to original SARL state types."""
import math
import numpy as np
from crowd_sim.envs.utils.state import FullState, ObservableState, JointState
from waffle_pi.obstacle_scan import scan_points


STATIC_SECTORS = 36
STATIC_PROXY_RADIUS_M = .03


def _scan_obstacles(scan, pose, robot_radius, people, *, offset=(0., 0., 0.)):
    """Convert nearest non-person lidar returns to conservative static proxies.

    This uses only the current range scan and detector tracks. It does not read
    simulator map/rectangle truth. One proxy per angular sector bounds SARL's
    variable actor set while preserving the outline visible to the robot.
    """
    if scan is None:
        return []
    ranges, angle_min, increment, range_min, range_max = scan
    values = np.asarray(ranges, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite([angle_min, increment, range_min, range_max]).all():
        raise ValueError("invalid static-obstacle scan metadata")
    valid = np.isfinite(values) & (values >= range_min) & (values <= range_max)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    local = scan_points(values, angle_min, increment, range_min, range_max, offset=offset)
    x, y, theta = map(float, pose)
    c, s = math.cos(theta), math.sin(theta)
    base = np.asarray([x, y])
    origin = base + np.asarray([c * offset[0] - s * offset[1],
                                s * offset[0] + c * offset[1]])
    world = local @ np.asarray([[c, s], [-s, c]]) + base
    radii = values[indices]
    if len(people):
        people = np.asarray(people, dtype=float).reshape(-1, 2)
        keep = np.ones(len(world), dtype=bool)
        for center in people:
            keep &= np.linalg.norm(world - center, axis=1) > .43
        world, radii, indices = world[keep], radii[keep], indices[keep]
    if not len(world):
        return []
    bearings = angle_min + indices * increment + float(offset[2])
    bins = (np.floor((bearings + math.pi) * STATIC_SECTORS / (2 * math.pi)).astype(int)
            % STATIC_SECTORS)
    chosen = []
    for sector in range(STATIC_SECTORS):
        rows = np.flatnonzero(bins == sector)
        if not len(rows):
            continue
        row = rows[np.argmin(radii[rows])]
        direction = world[row] - origin
        distance = float(np.linalg.norm(direction))
        if distance <= 1e-8:
            continue
        # Place the proxy center one proxy radius outside the measured surface.
        # SARL's robot+proxy radii then put the robot-center contact boundary
        # one robot radius before the surface. Shifting by the robot radius too
        # would double-count the footprint and let the base reach the wall.
        center = world[row] + direction / distance * STATIC_PROXY_RADIUS_M
        chosen.append(ObservableState(float(center[0]), float(center[1]), 0., 0., STATIC_PROXY_RADIUS_M))
    return chosen


def joint_state(obs, tracker, human_radius=.3, retain_predicted=False, max_range=None,
                static_scan=None, scan_pose=None, robot_radius=None, scan_offset=(0., 0., 0.)):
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
    if static_scan is not None:
        people.extend(_scan_obstacles(static_scan, (x, y, theta) if scan_pose is None else scan_pose,
                                      r if robot_radius is None else robot_radius,
                                      tracks[visible, :2], offset=scan_offset))
    return JointState(own,people)
