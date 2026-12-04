"""Verify upstream SARL-generated actors fit the requested square rooms."""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party/sarl"))
from sarl_waffle.scenarios import PaperScenarios, RESET_CLEARANCE_M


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
                                    radius + other_radius + RESET_CLEARANCE_M + .0009,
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
                        sx, sy, heading = case["robot_start"]
                        gx, gy = case["robot_goal"]
                        self.assertGreaterEqual(
                            half - max(abs(sx), abs(sy)),
                            robot_radius + RESET_CLEARANCE_M - 1e-9,
                        )
                        self.assertAlmostEqual(
                            math.hypot(gx - sx, gy - sy),
                            2. * (half - max(robot_radius, .3) - .04),
                            places=7,
                        )
                        self.assertAlmostEqual(
                            math.atan2(math.sin(math.atan2(gy - sy, gx - sx) - heading),
                                       math.cos(math.atan2(gy - sy, gx - sx) - heading)),
                            0., places=7,
                        )
                        self.assertEqual(len(case["humans"]), 5)
                        self.assertAlmostEqual(case["robot_start"][1],
                                               -case["robot_goal"][1])
                        for x0, y0, x1, y1 in case["rectangles_m"]:
                            self.assertLessEqual(max(abs(x0), abs(x1)), half)
                            self.assertLessEqual(max(abs(y0), abs(y1)), half)
                            sx, sy = case["robot_start"][:2]
                            gx, gy = case["robot_goal"]
                            for x, y in ((sx, sy), (gx, gy),
                                         *[tuple(person["start"]) for person in case["humans"]]):
                                dx = max(x0 - x, 0., x - x1)
                                dy = max(y0 - y, 0., y - y1)
                                self.assertGreaterEqual(math.hypot(dx, dy), radius + .04)


if __name__ == "__main__":
    unittest.main()
