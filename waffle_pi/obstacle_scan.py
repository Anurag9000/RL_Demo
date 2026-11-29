"""Body-frame range features and point geometry shared by Gazebo and ROS."""
import math

import numpy as np

SECTORS = 36


def scan_points(ranges, angle_min, increment, range_min, range_max, *, offset=(0., 0., 0.)):
    raw = np.asarray(ranges, dtype=float)
    valid = np.isfinite(raw) & (raw >= range_min) & (raw <= range_max)
    angle = angle_min + np.arange(raw.size)[valid] * increment + offset[2]
    return np.column_stack((raw[valid] * np.cos(angle) + offset[0],
                            raw[valid] * np.sin(angle) + offset[1]))


def scan_features(points, range_max, coverage):
    """Minimum observed distance per angular sector, plus a coverage flag."""
    features = np.full(SECTORS + 1, 1., dtype=np.float32)
    features[-1] = float(coverage)
    if not coverage:
        features[:-1] = 0.
        return features
    bearings = np.arctan2(points[:, 1], points[:, 0])
    bins = (np.floor((bearings + math.pi) * SECTORS / (2 * math.pi)).astype(int)
            % SECTORS)
    np.minimum.at(features[:-1], bins, np.linalg.norm(points, axis=1) / range_max)
    return features


def body_frame(robot_node, temporal_edges, spatial_edges, visible):
    """Express actor inputs in the robot frame, leaving world-frame GST inputs intact."""
    import torch

    angle = robot_node[..., 6:7]
    c, s = angle.cos(), angle.sin()

    def rotate(points):
        x, y = points[..., :1], points[..., 1:]
        return torch.cat((c * x + s * y, -s * x + c * y), dim=-1)

    goal = rotate(robot_node[..., 3:5] - robot_node[..., :2])
    robot = torch.cat((torch.zeros_like(goal), robot_node[..., 2:3], goal,
                       robot_node[..., 5:6], torch.zeros_like(angle)), dim=-1)
    spatial = torch.cat([rotate(points) for points in spatial_edges.split(2, dim=-1)], dim=-1)
    spatial = torch.where(visible[..., None].bool(), spatial, 15.)
    return robot, rotate(temporal_edges), spatial
