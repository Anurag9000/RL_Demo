"""Command transport for a policy-only TurtleBot3 adapter.

This module selects a ROS message transport; it does not make navigation decisions.
"""


def command_transport(policy_only, request_mode, message_type):
    if policy_only and request_mode:
        raise ValueError('Policy-only command output and gated request mode are mutually exclusive')
    if message_type not in ('stamped', 'twist'):
        raise ValueError('Command type must be stamped or twist')
    if not policy_only and message_type != 'stamped':
        raise ValueError('Shadow and request interfaces require TwistStamped')
    return ('/cmd_vel' if policy_only else
            '/crowdnav/cmd_vel_requested' if request_mode else '/crowdnav/cmd_vel_shadow'), message_type


def validate_policy_checkpoint(manifest, native, policy_only):
    if (policy_only or manifest.get('waffle_paper_policy_only',False)) and (not native or not manifest.get('waffle_native_action') or
                        not manifest.get('waffle_paper_policy_only') or
                        manifest.get('waffle_tracking_contract') != 'nearest_v1' or
                        manifest.get('waffle_action_contract') != 'signed_tanh_v1' or
                        manifest.get('waffle_attention_contract') != 'no_visible_zero_v1' or
                        manifest.get('waffle_observation_contract') != 'reuse_fresh_v1' or
                        manifest.get('waffle_transport_contract','raw_v1') not in ('raw_v1','robotis_ros2_centistep_v1') or
                        manifest.get('waffle_obstacle_policy', False) or
                        manifest.get('waffle_forecast_mode', 'gst') != 'gst'):
        raise ValueError('Policy-only output requires a native policy-only GST checkpoint without obstacle inputs')
    if policy_only or manifest.get('waffle_paper_policy_only',False):
        from .checkpoints import check_gst_identity
        identity=manifest.get('waffle_gst_identity')
        check_gst_identity(identity,identity,required=True)


def make_command(v, w, stamped, stamp, twist_type, stamped_type):
    message = stamped_type() if stamped else twist_type()
    twist = message.twist if stamped else message
    if stamped:
        message.header.stamp = stamp
        message.header.frame_id = 'base_link'
    twist.linear.x, twist.angular.z = float(v), float(w)
    return message
