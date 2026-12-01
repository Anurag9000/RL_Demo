import tempfile
import json
import unittest
from pathlib import Path
import torch
from waffle_pi.native import native_twist,check_checkpoint,safety_parameters
from waffle_pi.dynamics import DriveLimits,wheels_to_twist
from waffle_pi.batched import native_targets,approximate_gate


class NativeAction(unittest.TestCase):
    def test_scalar_tensor(self):
        lim=DriveLimits(max_linear=.1,max_angular=.5)
        a=torch.tensor([[2.,-1.],[-1.,3.],[0.,0.]])
        targets=native_targets(a,lim)
        for z,wheels in zip(a,targets):
            v,w=wheels_to_twist(wheels.tolist(),lim)
            expected=native_twist(z.tolist(),lim)
            self.assertAlmostEqual(v,expected[0],places=6)
            self.assertAlmostEqual(w,expected[1],places=6)
    def test_signed_policy_action_preserves_reverse_and_legacy_does_not(self):
        limits=DriveLimits(max_linear=.1,max_angular=.5)
        self.assertAlmostEqual(native_twist([-1.,.2],limits,signed=True)[0],-.1*__import__('math').tanh(1.))
        self.assertEqual(native_twist([-1.,.2],limits)[0],0.)
        self.assertAlmostEqual(native_twist([1.,.2],limits,signed=True)[0],.1*__import__('math').tanh(1.))

    def test_signed_worker_profile_rejects_inconsistent_hashes(self):
        from waffle_pi.profile import verify_signed_worker
        verify_signed_worker({'worker_sha256':'signed','signed_worker_sha256':'signed'},'signed')
        with self.assertRaises(ValueError):
            verify_signed_worker({'worker_sha256':'old','signed_worker_sha256':'signed'},'signed')
        with self.assertRaises(ValueError):
            verify_signed_worker({'worker_sha256':'signed'},'signed')

    def test_robotis_transport_truncates_both_signed_commands(self):
        from waffle_pi.command_transport import transport_twist
        self.assertEqual(transport_twist((-.019,.029),'robotis_ros2_centistep_v1'),(-.01,.02))
        self.assertEqual(transport_twist((-.009,.009),'robotis_ros2_centistep_v1'),(0.,0.))
        self.assertEqual(transport_twist((-.019,.029),'raw_v1'),(-.019,.029))
        with self.assertRaises(ValueError): transport_twist((0.,0.),'unknown')

    def test_gate(self):
        lim=DriveLimits(max_linear=.1,max_angular=.5)
        pose=torch.zeros(2,3)
        wheels=torch.zeros(2,2)
        target=native_targets(torch.ones(2,2),lim)
        humans=torch.tensor([[[.3,0.,.25]],[[2.,0.,.25]]])
        result,blocked=approximate_gate(pose,wheels,target,humans,2.5,lim,safety_parameters(None,.25))
        self.assertEqual(blocked.tolist(),[True,False])
        torch.testing.assert_close(result[0],torch.zeros(2))
        torch.testing.assert_close(result[1],target[1])
    def test_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            checkpoint=root/'checkpoints'/'p.pt'
            checkpoint.parent.mkdir()
            with self.assertRaises(ValueError):
                check_checkpoint(checkpoint,True)
            (root/'run_args.json').write_text(json.dumps({'waffle_native_action':True,'waffle_speed':.1}))
            check_checkpoint(checkpoint,True,{'waffle_speed':.1})
            with self.assertRaises(ValueError):
                check_checkpoint(checkpoint,False)
