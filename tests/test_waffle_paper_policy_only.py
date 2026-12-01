import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from gazebo_sim.vector_env import PerWorld
from waffle_pi.native import check_checkpoint
from waffle_pi.paper_objective import forecast_reward, progress_reward

class PaperPolicyOnlyTests(unittest.TestCase):
    def test_requested_twist_passes_without_scan_or_gate(self):
        world = PerWorld.__new__(PerWorld)
        world.args = SimpleNamespace(waffle_paper_policy_only=True)
        self.assertEqual(world.guard((.08, -.3)), ((.08, -.3), False))
        self.assertEqual(world.gate_reason, 'policy_only')

    def test_paper_reward_terms_and_terminal_mask(self):
        self.assertAlmostEqual(progress_reward(3., 2.5), 1.)
        overlaps = torch.tensor([[[True, True, False]], [[False, True, False]], [[True, False, False]], [[False, False, False]]])
        result = forecast_reward(overlaps, torch.tensor([False, False, True, False]), -20.)
        torch.testing.assert_close(result, torch.tensor([-10., -5., 0., 0.]))

    def test_checkpoint_mode_is_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'checkpoints').mkdir()
            ckpt = root/'checkpoints'/'model.pt'; ckpt.touch()
            manifest = root/'run_args.json'
            manifest.write_text(json.dumps({'waffle_native_action': True}))
            check_checkpoint(ckpt, True, {'waffle_paper_policy_only': False})
            with self.assertRaisesRegex(ValueError, 'waffle_paper_policy_only'):
                check_checkpoint(ckpt, True, {'waffle_paper_policy_only': True})
            manifest.write_text(json.dumps({'waffle_native_action': True, 'waffle_paper_policy_only': True}))
            check_checkpoint(ckpt, True, {'waffle_paper_policy_only': True})
            with self.assertRaisesRegex(ValueError, 'waffle_paper_policy_only'):
                check_checkpoint(ckpt, True, {'waffle_paper_policy_only': False})

if __name__ == '__main__': unittest.main()
