"""Verify upstream SARL-generated actors fit the requested square rooms."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/sarl"))
from sarl_waffle.scenarios import PaperScenarios


class SARLRoomBoundsTests(unittest.TestCase):
    def test_all_sweep_rooms_and_human_speeds_keep_actors_inside(self):
        for area in (5., 10., 15.):
            half = math.sqrt(area) / 2.
            for speed in (.25, .5):
                for robot_radius in (.208, .25):
                    scenarios = PaperScenarios(
                        robot_radius=robot_radius, robot_speed=.2,
                        human_speed=speed, time_limit=50, time_step=.5,
                        seed=457, room_area_m2=area,
                    )
                    self.assertAlmostEqual(scenarios.env.square_width,
                                           math.sqrt(area) - .68, places=7)
                    self.assertAlmostEqual(
                        scenarios.env.circle_radius,
                        half - max(robot_radius, .3) - .04, places=7,
                    )
                    for case_index in range(20):
                        try:
                            case = scenarios.generate("train")
                        except Exception as exc:
                            self.fail(
                                f"generation failed for area={area}, speed={speed}, "
                                f"robot_radius={robot_radius}, case_index={case_index}: "
                                f"{type(exc).__name__}: {exc}"
                            )
                        agents = [
                            (case["robot_start"][0], case["robot_start"][1], robot_radius),
                            *[(p[0], p[1], h["radius"])
                              for h in case["humans"] for p in (h["start"],)],
                        ]
                        for i, (x, y, radius) in enumerate(agents):
                            for ox, oy, other_radius in agents[:i]:
                                self.assertGreaterEqual(
                                    math.hypot(x - ox, y - oy),
                                    radius + other_radius + .0009,
                                )
                        for x, y, radius in (
                            (case["robot_start"][0], case["robot_start"][1], robot_radius),
                            (case["robot_goal"][0], case["robot_goal"][1], robot_radius),
                            *[(p[0], p[1], h["radius"])
                              for h in case["humans"]
                              for p in (h["start"], *h["waypoints"])],
                        ):
                            self.assertLessEqual(abs(x) + radius, half - .039)
                            self.assertLessEqual(abs(y) + radius, half - .039)
                        self.assertEqual(len(case["humans"]), 5)
                        self.assertAlmostEqual(case["robot_start"][1],
                                               -case["robot_goal"][1])


if __name__ == "__main__":
    unittest.main()
