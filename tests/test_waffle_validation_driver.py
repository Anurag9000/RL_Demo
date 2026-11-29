import unittest

from scripts.train_waffle_until_validated import evaluate_args, improves, passes, select_arms, stop_reason, verify_metrics


def metrics(success=.90, collision=.04, gate=.20):
    return dict(success_ci95=[success, 1.], collision_ci95=[0., collision],
                gate_intervention_fraction=gate)


class ValidationDriverTest(unittest.TestCase):
    def test_single_arm_overrides_use_disjoint_gpu_local_worker_cores(self):
        from unittest.mock import patch
        with patch('os.sched_getaffinity',return_value=set(range(64))):
            self.assertEqual(select_arms(False,'control8','48-63'),[('control8',8,1,'48-63')])
            with self.assertRaises(ValueError):
                select_arms(False,'control8','0-31')
            with self.assertRaises(ValueError):
                select_arms(False,'control8','48-60')
            with self.assertRaises(ValueError):
                select_arms(False,'both','48-63')
            with self.assertRaises(ValueError):
                select_arms(True,'control8',None)

    def test_gate_thresholds_and_streak(self):
        self.assertTrue(passes(metrics(.85, .05, .30)))
        self.assertFalse(passes(metrics(.84, .05, .30)))
        self.assertFalse(passes(metrics(.95, .051, .30)))
        self.assertFalse(passes(metrics(.95, .04, .31)))
        self.assertIsNone(stop_reason(2, 10, 10))
        self.assertEqual(stop_reason(3, 10, 10), 'validation_target_reached')

    def test_plateau_is_failure_and_requires_warmup(self):
        self.assertIsNone(stop_reason(0, 4, 5))
        self.assertIsNone(stop_reason(0, 3, 6))
        self.assertEqual(stop_reason(0, 4, 6), 'validation_plateau_target_unmet')

    def test_noise_and_safer_ties(self):
        self.assertFalse(improves(metrics(.905), metrics()))
        self.assertTrue(improves(metrics(.92), metrics()))
        self.assertTrue(improves(metrics(.90, .02), metrics()))
        self.assertFalse(improves(metrics(.89, .02), metrics()))

    def test_evaluation_requires_independent_complete_cases(self):
        from pathlib import Path
        with self.assertRaises(ValueError):
            evaluate_args(Path('checkpoint'), Path('output'), 'train', 2, 128, 8)
        cmd = evaluate_args(Path('checkpoint'), Path('output'), 'validation', 2, 128, 8)
        self.assertEqual(cmd[cmd.index('--waffle-scene-split') + 1], 'validation')
        report = dict(metrics(), backend='gazebo', scene_split='validation', episodes=128,
                      unique_scenarios=128, paper_trace_offline_verification={'passed': True})
        self.assertEqual(verify_metrics(report, 'validation', 128), report)
        with self.assertRaises(ValueError):
            verify_metrics(dict(report, unique_scenarios=127), 'validation', 128)
