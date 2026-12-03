"""Conservative command gate logic, independent of the neural policy.

Not a certified safety system. Clearances, braking, latency and sensor
coverage require supervised measurement. Fails closed on invalid input.
"""
import math
from .dynamics import DriveLimits, wheels_to_twist


def safe_command(v, w, ranges, range_min, range_max, *, fresh, armed,
                 estop, footprint=0.25, sensor_offset=0.064,
                 margin=0.15, latency=0.3, braking=0.3, measured_speed=0., measured_angular=0.):
    params = (v,w,range_min,range_max,footprint,sensor_offset,margin,latency,braking,measured_speed,measured_angular)
    if (not fresh or not armed or estop or not all(map(math.isfinite,params))
            or range_min < 0 or range_max <= range_min
            or min(footprint,margin,braking) <= 0 or min(sensor_offset,latency)<0):
        return 0.,0.
    # Initial commissioning caps. Reject reverse or invalid command.
    if v < 0:
        return 0.,0.
    v,w = min(v,0.10),max(-0.50,min(w,0.50))
    valid = []
    for x in ranges:
        if x==-math.inf:
            return 0.,0.
        if math.isfinite(x):
            if x < range_min:
                return 0.,0.
            if x <= range_max:
                valid.append(x)
    if not valid:
        return 0.,0.
    # All-around clearance: deliberately conservative, including rotation.
    speed=max(v,abs(measured_speed))
    # Bound translation conservatively using measured speed, not just the
    # requested command. The circumscribed footprint covers rotation.
    clearance=footprint+sensor_offset+margin+speed*latency+speed*speed/(2*braking)
    if abs(measured_speed)>.26 or abs(measured_angular)>1.82:
        return 0.,0.
    if min(valid) <= clearance:
        return 0.,0.
    limits = DriveLimits()
    l = (v-limits.wheel_separation*w/2)/limits.wheel_radius
    r = (v+limits.wheel_separation*w/2)/limits.wheel_radius
    scale = max(1.,abs(l)/limits.max_wheel,abs(r)/limits.max_wheel)
    return wheels_to_twist((l/scale,r/scale),limits)


def scan_coverage(ranges,angle_increment,range_min,range_max,min_fraction=.5):
    """Reject partial, sparse or invalid scan coverage conservatively."""
    if (len(ranges)<32 or not all(map(math.isfinite,(angle_increment,range_min,range_max,min_fraction)))
            or not 0<min_fraction<=1 or range_min<0 or range_max<=range_min
            or abs(angle_increment)*len(ranges)<2*math.pi-.10
            or abs(angle_increment)*(len(ranges)-1)>2*math.pi+1e-4):
        return False
    # Reject unknown returns when they occupy too much of any octant.
    for i in range(8):
        section=ranges[i*len(ranges)//8:(i+1)*len(ranges)//8]
        if sum(math.isfinite(x) and range_min<=x<=range_max for x in section)/len(section)<min_fraction:
            return False
    return True


def directional_command(v, w, ranges, range_min, range_max, *, fresh, armed, estop,
                        angle_min, angle_increment, offset, footprint=.25,
                        sensor_offset=.064, margin=.15, latency=.5, braking=.3,
                        measured_speed=0., measured_angular=0., max_linear=.10):
    """Guard a forward stopping envelope, including measured residual motion."""
    import numpy as np
    from .obstacle_scan import scan_points

    values = (v, w, angle_min, angle_increment, *offset, footprint, sensor_offset,
              margin, latency, braking, measured_speed, measured_angular, max_linear)
    if (not fresh or not armed or estop or not all(map(math.isfinite, values))
            or footprint <= 0 or margin <= 0 or latency < 0 or braking <= 0
            or max_linear <= 0 or v < 0 or abs(measured_speed) > .26 or abs(measured_angular) > 1.82
            or not scan_coverage(ranges, angle_increment, range_min, range_max)):
        return (0., 0.), 'invalid_or_stale'
    raw = np.asarray(ranges)
    if np.isneginf(raw).any() or (np.isfinite(raw) & (raw < range_min)).any():
        return (0., 0.), 'near_return'
    points = scan_points(raw, angle_min, angle_increment, range_min, range_max, offset=offset)
    v, w = min(v, max_linear), max(-.50, min(w, .50))
    distance = np.linalg.norm(points, axis=1)
    if (distance <= footprint).any():
        return (0., 0.), 'footprint'
    # Cover straight through curved motion over both requested and measured
    # stopping distances. Lateral inflation bounds deviation from the chord.
    translation_blocked = False
    for measured, speed, yaw in ((False, v, w), (True, measured_speed, measured_angular)):
        # Gazebo wheel odometry reports a few micrometres per second of
        # numerical drift at rest. Treating that as residual travel can
        # classify a nearby wall anywhere in front of the tiny swept segment
        # as an imminent collision and permanently brake a stationary robot.
        # A 1 cm/s deadband is below the stopping model's useful resolution;
        # requested motion still goes through the full envelope below.
        if abs(speed) < (1e-2 if measured else 1e-6):
            continue
        time = latency + abs(speed) / braking
        length = abs(speed) * latency + speed * speed / (2 * braking)
        along = points[:, 0] * math.copysign(1., speed)
        lateral = np.abs(points[:, 1])
        bulge = length * math.sin(min(math.pi / 2, abs(yaw) * time))
        nearest = np.hypot(along - np.clip(along, 0., length), np.maximum(lateral - bulge, 0.))
        # Allow motion away from a close return behind the swept center.
        # A near-side return stays conservative when turning.
        approaching = (along > -bulge) | (nearest < distance - 1e-7)
        if ((nearest <= footprint + margin) & approaching).any():
            if measured:
                return (0., 0.), 'braking'
            v = 0.
            translation_blocked = True
    if v == 0. and w != 0. and (distance <= footprint + margin / 2).any():
        return (0., 0.), 'turn_clearance'
    limits = DriveLimits()
    left = (v - limits.wheel_separation * w / 2) / limits.wheel_radius
    right = (v + limits.wheel_separation * w / 2) / limits.wheel_radius
    scale = max(1., abs(left) / limits.max_wheel, abs(right) / limits.max_wheel)
    return wheels_to_twist((left / scale, right / scale), limits), 'translation_envelope' if translation_blocked else 'ok'
