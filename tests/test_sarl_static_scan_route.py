from types import SimpleNamespace as N

from sarl_waffle.static_scan_route import next_waypoint


def own():
    return N(px=0., py=0., gx=0., gy=1.5, radius=.208)


def test_scan_proxy_on_direct_route_produces_side_waypoint_with_clearance():
    proxy = N(px=0., py=.6, radius=.03)
    waypoint = next_waypoint(own(), [proxy])
    assert waypoint != (0., 1.5)
    # A* selects one stable side and leaves the inflated proxy footprint clear.
    assert abs(waypoint[0]) > .25
    assert ((waypoint[0] - proxy.px) ** 2 + (waypoint[1] - proxy.py) ** 2) ** .5 > .208 + .03 + .15
    assert waypoint == next_waypoint(own(), [proxy])


def test_clear_goal_segment_ignores_unrelated_proxy():
    proxy = N(px=1., py=.2, radius=.03)
    assert next_waypoint(own(), [proxy]) == (0., 1.5)


def test_dynamic_people_are_left_to_the_existing_crowd_expert():
    person = N(px=0., py=.6, radius=.3)
    assert next_waypoint(own(), [person]) == (0., 1.5)

