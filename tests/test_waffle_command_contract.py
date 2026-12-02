import unittest
from types import SimpleNamespace
from waffle_pi.command_contract import command_transport, make_command, validate_policy_checkpoint


class Twist:
    def __init__(self):
        self.linear = SimpleNamespace(x=0.)
        self.angular = SimpleNamespace(z=0.)


class TwistStamped:
    def __init__(self):
        self.header = SimpleNamespace(stamp=None, frame_id='')
        self.twist = Twist()


class CommandContractTests(unittest.TestCase):
    def test_explicit_transport_and_exclusive_modes(self):
        self.assertEqual(command_transport(False, False, 'stamped'), ('/crowdnav/cmd_vel_shadow', 'stamped'))
        self.assertEqual(command_transport(False, True, 'stamped'), ('/crowdnav/cmd_vel_requested', 'stamped'))
        self.assertEqual(command_transport(True, False, 'stamped'), ('/cmd_vel', 'stamped'))
        self.assertEqual(command_transport(True, False, 'twist'), ('/cmd_vel', 'twist'))
        with self.assertRaises(ValueError): command_transport(True, True, 'stamped')
        with self.assertRaises(ValueError): command_transport(False, True, 'twist')

    def test_both_message_types_preserve_policy_values(self):
        for stamped in (False, True):
            message=make_command(.071, -.29, stamped, 'time', Twist, TwistStamped)
            command=message.twist if stamped else message
            self.assertEqual((command.linear.x,command.angular.z),(.071,-.29))
            if stamped:
                self.assertEqual((message.header.stamp,message.header.frame_id),('time','base_link'))

    def test_direct_output_requires_matching_policy_contract(self):
        good={'waffle_native_action': True, 'waffle_paper_policy_only': True, 'waffle_tracking_contract': 'nearest_v1', 'waffle_action_contract': 'signed_tanh_v1', 'waffle_attention_contract': 'no_visible_zero_v1', 'waffle_observation_contract': 'reuse_fresh_v1', 'waffle_gst_identity': {'args_sha256':'a'*64,'weights_sha256':'b'*64}}
        validate_policy_checkpoint(good, True, True)
        with self.assertRaisesRegex(ValueError, 'complete GST'):
            validate_policy_checkpoint({k:v for k,v in good.items() if k!='waffle_gst_identity'},True,True)
        with self.assertRaises(ValueError):
            validate_policy_checkpoint({k:v for k,v in good.items() if k!='waffle_attention_contract'},True,True)
        with self.assertRaises(ValueError):
            validate_policy_checkpoint({k:v for k,v in good.items() if k!='waffle_observation_contract'},True,True)
        for invalid in ({}, {'waffle_native_action': True}, {**good,'waffle_obstacle_policy':True},
                        {**good,'waffle_forecast_mode':'persistence'}):
            with self.assertRaises(ValueError): validate_policy_checkpoint(invalid, True, True)
        with self.assertRaises(ValueError): validate_policy_checkpoint(good, False, True)
        with self.assertRaises(ValueError): validate_policy_checkpoint({'waffle_paper_policy_only': True}, True, False)
        validate_policy_checkpoint({}, False, False)

if __name__ == '__main__': unittest.main()
