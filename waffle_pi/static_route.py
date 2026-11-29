"""Visibility-graph distances for rectangular simulation fixtures."""
import math

import numpy as np


def clear_segment(start, end, rectangles):
    start, end = np.asarray(start), np.asarray(end)
    direction = end - start
    for rect in rectangles:
        lo, hi = 0., 1.
        for axis in range(2):
            if abs(direction[axis]) < 1e-8:
                if not rect[axis] < start[axis] < rect[axis + 2]:
                    break
                continue
            t0 = (rect[axis] - start[axis]) / direction[axis]
            t1 = (rect[axis + 2] - start[axis]) / direction[axis]
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
            if lo >= hi - 1e-8:
                break
        else:
            return False
    return True


class StaticRoute:
    def __init__(self, goal, rectangles, arena, clearance, robot_radius=.25):
        raw = np.asarray(rectangles, dtype=float).reshape(-1, 4)
        self.solids = raw + [-robot_radius, -robot_radius, robot_radius, robot_radius]
        self.rectangles = raw + [-clearance, -clearance, clearance, clearance]
        nodes = [goal]
        for x0, y0, x1, y1 in self.rectangles:
            for corner in ((x0, y0), (x0, y1), (x1, y0), (x1, y1)):
                if (max(map(abs, corner)) < arena - clearance and
                        clear_segment(corner, corner, self.rectangles)):
                    nodes.append(corner)
        self.nodes = np.asarray(nodes)
        self.distance = np.full(len(self.nodes), math.inf)
        self.distance[0] = 0.
        remaining = set(range(len(nodes)))
        while remaining:
            i = min(remaining, key=self.distance.__getitem__)
            remaining.remove(i)
            for j in remaining:
                if clear_segment(self.nodes[i], self.nodes[j], self.rectangles):
                    cost = self.distance[i] + np.linalg.norm(self.nodes[i] - self.nodes[j])
                    self.distance[j] = min(self.distance[j], cost)

    def next(self, position):
        distances = self.distance + np.linalg.norm(self.nodes - position, axis=1)
        order = np.argsort(distances, kind='stable')
        for i in order:
            if distances[i] < math.inf and clear_segment(position, self.nodes[i], self.rectangles):
                return self.nodes[i], distances[i]
        # Inside an inflated obstacle, reach a visible boundary corner before
        # following the graph. The direct line to the goal crosses the solid.
        inside = np.all((position > self.rectangles[:, :2]) &
                        (position < self.rectangles[:, 2:]), axis=1)
        if inside.any():
            others = self.rectangles[~inside]
            for i in order:
                if i and np.isfinite(distances[i]) and clear_segment(position, self.nodes[i], others) and clear_segment(position, self.nodes[i], self.solids):
                    return self.nodes[i], distances[i]
        return self.nodes[0], math.inf
