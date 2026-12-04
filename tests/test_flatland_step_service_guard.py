"""Adapter guard tests for Arena world-step service failures."""
from types import SimpleNamespace

from sarl_waffle.arena_flatland_env import require_successful_step_service, settle_reset_world


def _collector(client, swallow_exception=False):
    collector = SimpleNamespace(_sim_step_client=client)

    def call_step(duration=None):
        if swallow_exception:
            try:
                collector._sim_step_client(duration)
            except OSError:
                return None
        else:
            return collector._sim_step_client(duration)

    collector.call_service_takeSimStep = call_step
    return collector


def test_step_guard_accepts_only_successful_world_step():
    collector = _collector(lambda _request: SimpleNamespace(success=True))
    require_successful_step_service(collector)
    assert collector.call_service_takeSimStep(0.5) is not None


def test_step_guard_rejects_false_service_response():
    collector = _collector(lambda _request: SimpleNamespace(success=False))
    require_successful_step_service(collector)
    try:
        collector.call_service_takeSimStep(0.5)
    except RuntimeError as error:
        assert "did not complete" in str(error)
    else:
        raise AssertionError("failed world step was accepted")


def test_step_guard_surfaces_exception_swallowed_by_pinned_arena():
    def unavailable(_request):
        raise OSError("ROS service unavailable")

    collector = _collector(unavailable, swallow_exception=True)
    require_successful_step_service(collector)
    try:
        collector.call_service_takeSimStep(0.5)
    except RuntimeError as error:
        assert "did not complete" in str(error)
        assert isinstance(error.__cause__, OSError)
    else:
        raise AssertionError("swallowed service exception was accepted")


def test_reset_settling_uses_ten_checked_hundredth_second_steps():
    calls = []
    collector = _collector(
        lambda duration: calls.append(duration) or SimpleNamespace(success=True)
    )
    require_successful_step_service(collector)
    settle_reset_world(collector)
    assert calls == [0.01] * 10


def test_reset_settling_stops_on_first_failed_checked_step():
    calls = []

    def fail_second(duration):
        calls.append(duration)
        return SimpleNamespace(success=len(calls) != 2)

    collector = _collector(fail_second)
    require_successful_step_service(collector)
    try:
        settle_reset_world(collector)
    except RuntimeError as error:
        assert "did not complete" in str(error)
    else:
        raise AssertionError("reset continued after an unsuccessful world step")
    assert calls == [0.01] * 2
