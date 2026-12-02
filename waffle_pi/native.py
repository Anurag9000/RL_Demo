"""Native Waffle policy contract and hardware gate approximation.

Gaussian samples remain latent z in the PPO buffer. A deterministic
environment transformation maps z to bounded velocity and yaw rate.
No Jacobian is needed when PPO is defined on the latent action distribution.
"""
import json
import math
from pathlib import Path

COMMISSION_V = .10
COMMISSION_W = .50


def native_twist(action,limits,*,signed=False):
    z0,z1=map(float,action)
    if not all(map(math.isfinite,(z0,z1))):
        raise ValueError("Non-finite native action")
    v=math.tanh(z0)
    return limits.max_linear*(v if signed else max(0.,v)),limits.max_angular*math.tanh(z1)


def reset_head(model):
    import torch
    with torch.no_grad():
        torch.nn.init.orthogonal_(model.dist.fc_mean.weight,gain=.01)
        model.dist.fc_mean.bias.copy_(model.dist.fc_mean.bias.new_tensor([.5,0.]))
        for p in model.dist.logstd.parameters():
            p.fill_(-.7)


def checkpoint_manifest(path, *, learner_state=False):
    directory=Path(path).resolve().parent
    manifest=(directory if learner_state else directory.parent)/'run_args.json'
    return json.loads(manifest.read_text()) if manifest.is_file() else {}


def resolve_gst_mask(explicit, *, native, checkpoint=None, learner_state=None):
    if explicit is not None:
        return explicit
    if learner_state:
        return bool(checkpoint_manifest(learner_state,learner_state=True).get('gst_adjacent_mask',False))
    if checkpoint:
        return bool(checkpoint_manifest(checkpoint).get('gst_adjacent_mask',False))
    return bool(native)


def check_checkpoint(path,native,expected=None):
    """Never silently reinterpret a Cartesian checkpoint as native or vice versa."""
    data=checkpoint_manifest(path)
    recorded=bool(data.get('waffle_native_action',False))
    if native!=recorded:
        raise ValueError("Checkpoint action contract differs from requested mode")
    if native and expected:
        for key,value in expected.items():
            recorded_value=(data.get(key,False) if key in ('gst_adjacent_mask', 'waffle_paper_policy_only')
                            else data.get(key,'raw_v1') if key=='waffle_transport_contract' else data.get(key))
            if recorded_value!=value:
                raise ValueError("Checkpoint profile mismatch: "+key)
    return data


def check_native_transfer(manifest,args):
    # This is weights-only initialization, never optimizer continuation.
    if not manifest.get('waffle_native_action') or not manifest.get('waffle_paper_policy_only'):
        raise ValueError('Native transfer requires a policy-only native checkpoint')
    if manifest.get('waffle_action_contract')!='signed_tanh_v1' or getattr(args,'waffle_action_contract',None)!='signed_tanh_v1':
        raise ValueError('Native transfer requires matching signed action semantics')
    if manifest.get('waffle_forecast_mode','gst')!='gst' or getattr(args,'waffle_forecast_mode','gst')!='gst':
        raise ValueError('Native transfer requires GST forecasts')
    if not manifest.get('waffle_gst_identity') or manifest['waffle_gst_identity']!=getattr(args,'waffle_gst_identity',None):
        raise ValueError('Native transfer requires the same identified GST predictor')
    for key in ('use_self_attn','use_hr_attn'):
        if key not in manifest or manifest[key]!=getattr(args,key,None):
            raise ValueError('Native transfer policy architecture mismatch: '+key)
    if manifest.get('waffle_obstacle_policy',False) or getattr(args,'waffle_obstacle_policy',False):
        raise ValueError('Native transfer requires the original policy input architecture')


def safety_parameters(path,radius):
    defaults=dict(footprint=radius,sensor_offset=.064,margin=.15,latency=.5,braking=.3)
    if path:
        data=json.loads(Path(path).read_text())
        if data.get('schema')!='waffle_safety_commissioning_v1':
            raise ValueError("Expected safety commissioning schema")
        defaults={k:float(data[k]) for k in defaults}
    if any(not math.isfinite(x) or x<=0 for x in defaults.values()) or defaults['latency']<.5 or defaults['footprint']<.20:
        raise ValueError("Invalid stopping model")
    if defaults['footprint']>radius:
        raise ValueError("Simulation radius must cover safety footprint")
    return defaults


def profile_contract(args):
    result={k:getattr(args,k) for k in ('waffle_speed','waffle_angular_speed',
        'waffle_radius','waffle_sensor_range','waffle_humans','gst_adjacent_mask')}
    if getattr(args,'waffle_fidelity_sha',None):
        result['waffle_fidelity_sha']=args.waffle_fidelity_sha
    if getattr(args,'waffle_gazebo',False):
        result['waffle_paper_policy_only']=bool(getattr(args,'waffle_paper_policy_only',False))
        if result['waffle_paper_policy_only']:
            result['waffle_tracking_contract']=getattr(args,'waffle_tracking_contract',None)
            result['waffle_action_contract']=getattr(args,'waffle_action_contract',None)
            result['waffle_attention_contract']=getattr(args,'waffle_attention_contract',None)
            result['waffle_observation_contract']=getattr(args,'waffle_observation_contract',None)
            result['waffle_transport_contract']=getattr(args,'waffle_transport_contract','raw_v1')
        result.update(waffle_gazebo=True,waffle_gazebo_model_sha=args.waffle_gazebo_model_sha,
                      waffle_gazebo_worker_sha=args.waffle_gazebo_worker_sha,
                      waffle_detector_sha=args.waffle_detector_sha,waffle_safety_sha=args.waffle_safety_sha)
    return result
