import json
from pathlib import Path
import tempfile
import unittest
import torch
from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import displacement_mask


from waffle_pi.native import resolve_gst_mask


class GSTMask(unittest.TestCase):
    def test_new_native_training_and_historical_checkpoint_modes(self):
        self.assertTrue(resolve_gst_mask(None,native=True))
        self.assertFalse(resolve_gst_mask(None,native=False))
        self.assertFalse(resolve_gst_mask(False,native=True))
        with tempfile.TemporaryDirectory() as root:
            manifest=Path(root)/'run_args.json'
            checkpoint=Path(root)/'checkpoints'/'00000.pt'
            self.assertFalse(resolve_gst_mask(None,native=True,checkpoint=checkpoint))
            manifest.write_text(json.dumps({'gst_adjacent_mask':True}))
            self.assertTrue(resolve_gst_mask(None,native=True,checkpoint=checkpoint))
            self.assertTrue(resolve_gst_mask(None,native=True,learner_state=Path(root)/'training_state.pt'))

    def test_adjacent_visibility_excludes_missing_position_from_deltas(self):
        v=torch.tensor([[[1.,0.,1.,1.,1.]]])
        positions=torch.tensor([1.,-999.,1.5,1.7,1.9])
        deltas=torch.diff(positions)
        validity=displacement_mask(v,True).flatten()[1:].bool()
        self.assertLess(float(deltas[validity].abs().max()),1.)

    def test_adjacent_visibility(self):
        v=torch.tensor([[[1.,0.,1.,1.,1.],[1.,1.,1.,1.,0.]]])
        adjacent=displacement_mask(v,True)
        torch.testing.assert_close(adjacent,torch.tensor([[[1.,0.,0.,1.,1.],[1.,1.,1.,1.,0.]]]))
        torch.testing.assert_close(displacement_mask(v),torch.tensor([[[1.,1.,0.,1.,1.],[1.,0.,0.,0.,0.]]]))
    def test_all_visible_identical(self):
        v=torch.ones(3,4,5)
        torch.testing.assert_close(displacement_mask(v),displacement_mask(v,True))
