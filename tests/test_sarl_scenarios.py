import math
from pathlib import Path
import sys
import unittest

# The repository also contains the newer CrowdNav++ ``crowd_sim`` package.
# This regression exercises the pinned upstream SARL environment used by the
# scenario adapter, so its package path must precede the repository root (the
# current working directory is otherwise imported first by Python).
SARL_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "sarl"
sys.path.insert(0, str(SARL_ROOT))

from sarl_waffle.scenarios import PaperScenarios, RESET_CLEARANCE_M


class CompactCircleCrossing(unittest.TestCase):
    def test_reset_geometry_preserves_cross_product_and_margin(self):
        for robot_radius in (.208, .25):
            for room_area in (5., 10., 15.):
                for human_speed in (.25, .5):
                    for seed in (0, 1, 17, 457):
                        with self.subTest(robot_radius=robot_radius, room_area=room_area,
                                          human_speed=human_speed, seed=seed):
                            scenarios = PaperScenarios(
                                robot_radius, .2, human_speed, 50, .5,
                                seed=seed, room_area_m2=room_area)
                            case = scenarios.generate('train')
                            self.assertEqual(len(case['humans']), 5)
                            self.assertEqual(case['family'], 'circle_crossing')
                            self.assertAlmostEqual(case['robot_goal'][0], -case['robot_start'][0], places=7)
                            self.assertAlmostEqual(case['robot_goal'][1], -case['robot_start'][1], places=7)

                            half = math.sqrt(room_area) / 2.
                            bodies = [(case['robot_start'][:2], robot_radius)]
                            bodies.extend((human['start'], human['radius']) for human in case['humans'])
                            for index, (position, radius) in enumerate(bodies):
                                self.assertLessEqual(max(map(abs, position)) + radius, half - .039)
                                for other_position, other_radius in bodies[index + 1:]:
                                    clearance = math.dist(position, other_position) - radius - other_radius
                                self.assertGreaterEqual(clearance, RESET_CLEARANCE_M + .0009)
                            for human in case['humans']:
                                self.assertEqual(human['radius'], .3)
                                self.assertEqual(human['speed'], human_speed)
                                self.assertAlmostEqual(human['waypoints'][1][0], -human['start'][0], places=7)
                                self.assertAlmostEqual(human['waypoints'][1][1], -human['start'][1], places=7)
                            expected_goal_distance = (math.sqrt(room_area) -
                                2. * max(robot_radius, .3) - .08)
                            self.assertAlmostEqual(
                                math.dist(case['robot_start'][:2], case['robot_goal']),
                                expected_goal_distance, places=6)
                            # Reset-only safety margin must not overwrite the
                            # configured SARL reward discomfort threshold.
                            self.assertAlmostEqual(scenarios.env.discomfort_dist, .2)

    def test_same_seed_reproduces_layout_and_different_seed_changes_it(self):
        def starts(seed):
            return PaperScenarios(.25, .2, .25, 50, .5, seed=seed,
                                  room_area_m2=5.).generate('train')['humans']

        self.assertEqual(starts(457), starts(457))
        self.assertNotEqual(starts(457), starts(458))


if __name__ == '__main__':
    unittest.main()
