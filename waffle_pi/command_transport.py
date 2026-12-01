"""Explicit simulation models for the robot's command transport."""
import math


def transport_twist(command, contract):
    v,w=map(float,command)
    if not math.isfinite(v) or not math.isfinite(w):
        raise ValueError('Non-finite command')
    if contract=='raw_v1':
        return v,w
    if contract=='robotis_ros2_centistep_v1':
        # ROBOTIS ROS 2 node casts each command multiplied by 100 to int32;
        # the corresponding OpenCR firmware multiplies the register by .01.
        return math.trunc(v*100.)/100.,math.trunc(w*100.)/100.
    raise ValueError('Unknown command transport contract')
