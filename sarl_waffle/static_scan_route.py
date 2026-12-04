"""Short-horizon route guidance from scan-derived static SARL actors.

The learned policy remains reactive and receives only its normal SARL state.
This small grid planner is used only by imitation teachers to avoid teaching
in-place rotations at a static block. Static proxies are identified by their
3 cm radius; detected pedestrians retain the configured 30 cm radius.
"""
import heapq
import math


def next_waypoint(own, actors, *, resolution=0.08, lookahead=0.48,
                  clearance=0.15, max_actor_radius=0.05):
    """Return a visible waypoint toward the goal, routing around scan proxies.

    Occupancy is the union of circles around current scan proxies, inflated by
    robot footprint, proxy radius, and the social safety reserve. Unknown cells
    stay traversable, so this does not require simulator map truth. If the
    direct segment is clear or there is no route in the local grid, the original
    goal is returned and the existing dynamic-pedestrian expert remains in
    control.
    """
    start = (float(own.px), float(own.py))
    goal = (float(own.gx), float(own.gy))
    if not all(math.isfinite(v) for v in (*start, *goal, resolution, lookahead,
                                          clearance, max_actor_radius)):
        raise ValueError("route inputs must be finite")
    if min(resolution, lookahead) <= 0 or clearance < 0 or max_actor_radius < 0:
        raise ValueError("invalid route planner dimensions")
    obstacles = []
    for actor in actors:
        radius = float(actor.radius)
        if radius <= max_actor_radius:
            x, y = float(actor.px), float(actor.py)
            if math.isfinite(x) and math.isfinite(y):
                obstacles.append((x, y, float(own.radius) + radius + clearance))
    if not obstacles:
        return goal

    def segment_clear(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        denom = dx * dx + dy * dy
        for ox, oy, radius in obstacles:
            t = 0. if denom == 0 else max(0., min(1., ((ox-a[0])*dx + (oy-a[1])*dy) / denom))
            if math.hypot(a[0] + t*dx - ox, a[1] + t*dy - oy) <= radius:
                return False
        return True

    if segment_clear(start, goal):
        return goal

    margin = max(0.75, lookahead + 2 * resolution)
    min_x = min(start[0], goal[0], *(o[0] for o in obstacles)) - margin
    max_x = max(start[0], goal[0], *(o[0] for o in obstacles)) + margin
    min_y = min(start[1], goal[1], *(o[1] for o in obstacles)) - margin
    max_y = max(start[1], goal[1], *(o[1] for o in obstacles)) + margin
    width = int(math.ceil((max_x-min_x) / resolution)) + 1
    height = int(math.ceil((max_y-min_y) / resolution)) + 1

    def cell(point):
        return (int(round((point[0]-min_x) / resolution)),
                int(round((point[1]-min_y) / resolution)))

    def position(node):
        return (min_x + node[0] * resolution, min_y + node[1] * resolution)

    start_cell, goal_cell = cell(start), cell(goal)
    occupied = set()
    for ox, oy, radius in obstacles:
        radius += resolution * math.sqrt(0.5)
        x0, x1 = max(0, int((ox-radius-min_x)/resolution)), min(width-1, int((ox+radius-min_x)/resolution))
        y0, y1 = max(0, int((oy-radius-min_y)/resolution)), min(height-1, int((oy+radius-min_y)/resolution))
        for ix in range(x0, x1+1):
            for iy in range(y0, y1+1):
                if math.hypot(*((position((ix, iy))[0]-ox,
                                position((ix, iy))[1]-oy))) <= radius:
                    occupied.add((ix, iy))
    occupied.discard(start_cell)
    occupied.discard(goal_cell)
    frontier = [(math.dist(start_cell, goal_cell), 0., start_cell)]
    costs = {start_cell: 0.}
    parent = {}
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1),
                  (1, 1), (-1, 1), (-1, -1), (1, -1))
    while frontier:
        _, cost, node = heapq.heappop(frontier)
        if cost != costs.get(node):
            continue
        if node == goal_cell:
            break
        for dx, dy in directions:
            neighbor = node[0] + dx, node[1] + dy
            if not (0 <= neighbor[0] < width and 0 <= neighbor[1] < height) or neighbor in occupied:
                continue
            if dx and dy and ((node[0]+dx, node[1]) in occupied or
                              (node[0], node[1]+dy) in occupied):
                continue
            new_cost = cost + (math.sqrt(2.) if dx and dy else 1.)
            if new_cost < costs.get(neighbor, math.inf):
                costs[neighbor] = new_cost
                parent[neighbor] = node
                estimate = math.dist(neighbor, goal_cell)
                heapq.heappush(frontier, (new_cost + estimate, new_cost, neighbor))
    if goal_cell not in costs:
        return goal

    route = [goal_cell]
    while route[-1] != start_cell:
        route.append(parent[route[-1]])
    route.reverse()
    waypoint = start
    for node in route[1:]:
        candidate = position(node)
        # A*'s 8-connected path is collision-free on the inflated grid, but a
        # straight-line expert can cut across the corner between grid nodes.
        # Only expose waypoints with a clear swept segment from the current
        # robot center. Continue along the route to find the furthest visible
        # node near the requested lookahead.
        if segment_clear(start, candidate):
            waypoint = candidate
        if math.dist(start, candidate) >= lookahead:
            break
    return waypoint
