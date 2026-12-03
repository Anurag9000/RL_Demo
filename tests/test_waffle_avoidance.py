import math

import numpy as np
import torch

from arguments import get_args
from waffle_pi.forecast_metrics import score_forecasts
from waffle_pi.human_dynamics import _valid_candidate
from waffle_pi.obstacle_scan import body_frame, scan_features, scan_points
from waffle_pi.safety import directional_command
from waffle_pi.static_route import StaticRoute


def test_scan_geometry_and_directional_gate():
    scan = np.full(360, 3.5)
    step = math.pi / 180
    scan[0] = .36  # rear
    opts = dict(fresh=True, armed=True, estop=False, angle_min=-math.pi,
                angle_increment=step, offset=(0., 0., 0.))
    points = scan_points(scan, -math.pi, step, .12, 3.5)
    features = scan_features(points, 3.5, True)
    assert np.isclose(features[0], .36/3.5)
    assert np.isclose(directional_command(.09, 0., scan, .12, 3.5, **opts)[0][0], .09)
    scan[180] = .42
    command, reason = directional_command(.09, .2, scan, .12, 3.5, **opts)
    assert command[0] == 0. and np.isclose(command[1], .2)
    assert reason == 'translation_envelope'
    command, reason = directional_command(.09, .2, scan, .12, 3.5,
                                            measured_speed=.09, **opts)
    assert command == (0., 0.) and reason == 'braking'


def test_simulation_gate_honors_point_two_cap_and_keeps_clear_turn():
    scan = np.full(360, 3.5)
    scan[0] = .36  # close return behind the robot, outside the forward sweep
    opts = dict(fresh=True, armed=True, estop=False, angle_min=-math.pi,
                angle_increment=math.pi/180, offset=(0.,0.,0.), max_linear=.2)
    command, reason = directional_command(.2, 0., scan, .12, 3.5, **opts)
    assert np.isclose(command[0], .2) and reason == 'ok'
    scan[180] = .50  # forward hazard blocks translation but leaves a turn
    command, reason = directional_command(.2, .25, scan, .12, 3.5, **opts)
    assert command[0] == 0. and np.isclose(command[1], .25)
    assert reason == 'translation_envelope'


def test_numerical_rest_drift_does_not_trigger_residual_braking():
    scan = np.full(360, 3.5)
    scan[180] = .35
    opts = dict(fresh=True, armed=True, estop=False, angle_min=-math.pi,
                angle_increment=math.pi/180, offset=(0.,0.,0.),
                measured_speed=3e-6, measured_angular=.015)
    command, reason = directional_command(0., .25, scan, .12, 3.5, **opts)
    assert command == (0., .25) and reason == 'ok'


def test_body_frame_matches_rotated_translated_scene():
    initial = torch.tensor([[[1., 2., .25, 2., 2., .10, 0.]]])
    rotated = torch.tensor([[[5., 6., .25, 5., 7., .10, math.pi/2]]])
    a = body_frame(initial, torch.tensor([[[.1, 0.]]]), torch.tensor([[[1., 0.]*6]]), torch.tensor([[True]]))
    b = body_frame(rotated, torch.tensor([[[0., .1]]]), torch.tensor([[[0., 1.]*6]]), torch.tensor([[True]]))
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, atol=1e-6, rtol=0)


def test_rectangles_detour_and_human_goal():
    rect = np.array([[0., 1., 2., 3.]])
    assert not _valid_candidate(np.array([1.7, 1.4]), 0, np.array([[-1., 2.]]),
                                 np.zeros((1, 2)), np.array([.25]), np.array([8., 8.]),
                                 np.array([8., 7.]), .25, 9., 0., rect)
    assert not _valid_candidate(np.array([3.5, 1.7]), 0, np.array([[-1., 2.]]),
                                 np.zeros((1, 2)), np.array([.25]), np.array([8., 8.]),
                                 np.array([8., 7.]), .25, 9., 0., rect)
    target, distance = StaticRoute([3., 2.], rect, 6., .49).next(np.array([-1., 2.]))
    assert distance > 4. and target[1] != 2.


def test_attention_off_flags_and_forecast_scores():
    args = get_args(['--no-use_self_attn', '--no-use_hr_attn'])
    assert not args.use_self_attn and not args.use_hr_attn
    humans = np.zeros((6, 1, 2))
    humans[:, 0, 0] = np.arange(6) * .1
    prediction = humans[1:].transpose(1, 0, 2)
    scores = score_forecasts([(humans[0], [True], prediction, [True], prediction, [True])], humans)
    assert scores['paired_forecasts'] == 1
    assert scores['gst_ade_sum_m'] == 0. and scores['persistence_fde_sum_m'] == .5


def test_route_inside_inflated_margin_does_not_point_through_box():
    route = StaticRoute([2., 0.], [[-.2, -.2, .2, .2]], 3., .49)
    waypoint, distance = route.next(np.array([-.5, 0.]))
    assert waypoint[0] < 0.
    assert abs(waypoint[1]) > .6
    assert distance > 2.5


def test_forecast_cost_is_bounded_masked_and_time_ordered():
    from rl.vec_env.vec_pretext_normalize import bounded_forecast_cost
    hazards = torch.zeros((4, 2, 5), dtype=torch.bool)
    hazards[0, 0, 0] = True
    hazards[1, 1, 2] = True
    hazards[2, :, :] = True
    terminal = torch.tensor([False, False, True, False])
    cost = bounded_forecast_cost(hazards, terminal, .01)
    torch.testing.assert_close(cost, torch.tensor([-.01, -.0025, 0., 0.]))
    assert 360 * abs(cost[0]) < 10.
