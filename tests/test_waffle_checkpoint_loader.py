import argparse
import io
import pickle
import tempfile
import unittest
from pathlib import Path
from waffle_pi.checkpoints import NamespaceUnpickler,load_gst_args


class CheckpointConfig(unittest.TestCase):
    def test_namespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'args.pickle'
            p.write_bytes(pickle.dumps(argparse.Namespace(obs_seq_len=5)))
            self.assertEqual(load_gst_args(p).obs_seq_len,5)
    def test_gst_identity_changes_with_weight_or_metadata(self):
        from waffle_pi.checkpoints import check_gst_identity,gst_checkpoint_identity
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'checkpoint'
            d.mkdir()
            args=d/'args.pickle'
            args.write_bytes(pickle.dumps(argparse.Namespace(num_epochs=1,obs_seq_len=5)))
            weights=d/'epoch_1.pt'
            weights.write_bytes(b'weights')
            first=gst_checkpoint_identity(d.parent)
            check_gst_identity(first,gst_checkpoint_identity(d.parent))
            weights.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'GST predictor differs'):
                check_gst_identity(first,gst_checkpoint_identity(d.parent))
            weights.write_bytes(b'weights')
            args.write_bytes(pickle.dumps(argparse.Namespace(num_epochs=1,obs_seq_len=4)))
            with self.assertRaisesRegex(ValueError,'GST predictor differs'):
                check_gst_identity(first,gst_checkpoint_identity(d.parent))

    def test_policy_only_requires_complete_matching_gst_identity(self):
        from waffle_pi.checkpoints import check_gst_identity
        good={'args_sha256':'a'*64,'weights_sha256':'b'*64}
        check_gst_identity(good,good,required=True)
        for bad in (None,{}, {'args_sha256':'a'*64},
                    {'args_sha256':'z'*64,'weights_sha256':'b'*64}):
            with self.assertRaisesRegex(ValueError,'complete GST'):
                check_gst_identity(bad,good,required=True)
        with self.assertRaisesRegex(ValueError,'differs'):
            check_gst_identity(good,{'args_sha256':'a'*64,'weights_sha256':'c'*64},required=True)
        check_gst_identity(None,good)  # historical non-policy-only artifacts

    def test_reject_unexpected_class(self):
        with self.assertRaises(pickle.UnpicklingError):
            NamespaceUnpickler(io.BytesIO(pickle.dumps(Path('.')))).load()

    def test_numpy2_loads_legacy_numpy1_scalar_without_global_mutation(self):
        import numpy as np
        import torch
        from waffle_pi.checkpoints import load_weights
        if int(np.__version__.split('.')[0])<2:
            self.skipTest('NumPy 2 compatibility path')
        scalar=np._core.multiarray.scalar
        original_module=scalar.__module__
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'legacy.pt'
            try:
                # Reproduce a checkpoint serialized with NumPy 1's module name.
                scalar.__module__='numpy.core.multiarray'
                torch.save({'value':np.float64(.375)},path)
            finally:
                scalar.__module__=original_module
            loaded=load_weights(path,'cpu',gst_metadata=True)
            self.assertAlmostEqual(float(loaded['value']),.375)
            self.assertEqual(scalar.__module__,original_module)
            # GST metadata mode still uses restricted loading.
            torch.save({'not_allowed':Path('untrusted')},path)
            with self.assertRaises(pickle.UnpicklingError):
                load_weights(path,'cpu',gst_metadata=True)

    def test_gst_scalar_metadata(self):
        import numpy as np
        import torch
        from waffle_pi.checkpoints import load_weights
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pt'
            torch.save({'model_state_dict':{'w':torch.ones(2)},'train_loss_epoch':np.float64(.4)},p)
            checkpoint=load_weights(p,'cpu',gst_metadata=True)
            torch.testing.assert_close(checkpoint['model_state_dict']['w'],torch.ones(2))
            self.assertAlmostEqual(float(checkpoint['train_loss_epoch']),.4)
