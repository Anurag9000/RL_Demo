import unittest
from types import SimpleNamespace
from waffle_pi.native import check_native_transfer

class NativeTransferTests(unittest.TestCase):
    def test_weights_only_transfer_requires_same_policy_family_and_action(self):
        gst={'args_sha256':'a'*64,'weights_sha256':'b'*64}
        args=SimpleNamespace(waffle_action_contract='signed_tanh_v1',waffle_forecast_mode='gst',
            waffle_gst_identity=gst,use_self_attn=True,use_hr_attn=True)
        source={'waffle_native_action':True,'waffle_paper_policy_only':True,
                'waffle_action_contract':'signed_tanh_v1','waffle_gst_identity':gst,
                'use_self_attn':True,'use_hr_attn':True}
        # Older attention/observation contracts are intentionally permitted for
        # weights-only adaptation; optimizer and rollout history are not copied.
        check_native_transfer(source,args)
        for changes in ({'waffle_native_action':False},{'waffle_action_contract':'forward_only'},
                        {'waffle_gst_identity':{'args_sha256':'other'}},
                        {'use_hr_attn':False},{'waffle_forecast_mode':'persistence'}):
            with self.assertRaises(ValueError):check_native_transfer({**source,**changes},args)
        with self.assertRaises(ValueError):check_native_transfer({k:v for k,v in source.items() if k!='use_hr_attn'},args)

if __name__=='__main__':unittest.main()
