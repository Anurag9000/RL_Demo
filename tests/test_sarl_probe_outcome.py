"""Keep probe manifests valid for every SARL terminal and nonterminal class."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "sarl"))
sys.path.insert(0, str(ROOT))

from crowd_sim.envs.utils.info import Collision, Danger, Nothing, ReachGoal, Timeout
from scripts.train_sarl_waffle import probe_terminal_outcome


class ProbeOutcomeTests(unittest.TestCase):
    def test_renderer_terminal_labels(self):
        cases = (
            (Collision(), True, "collision"),
            (ReachGoal(), True, "reach_goal"),
            (Timeout(), True, "timeout"),
            (Danger(.1), False, "not_terminal"),
            (Nothing(), False, "not_terminal"),
            (Nothing(), True, "Nothing"),
        )
        for info, done, expected in cases:
            with self.subTest(info=type(info).__name__, done=done):
                self.assertEqual(probe_terminal_outcome(info, done), expected)


if __name__ == "__main__":
    unittest.main()
