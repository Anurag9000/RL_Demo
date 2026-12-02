"""Replay saved actor inputs and recurrent resets through an exact checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from arguments import get_args
from rl.networks.model import Policy
from waffle_pi.checkpoints import load_weights
from waffle_pi.offline_metrics import publish_json
from waffle_pi.spaces import spaces


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output')
    opts=parser.parse_args()
    checkpoint=Path(opts.checkpoint);trace_path=Path(opts.trace)
    manifest_path=checkpoint.resolve().parent.parent/'run_args.json'
    manifest=json.loads(manifest_path.read_text())
    with np.load(trace_path,allow_pickle=False) as trace:
        stored_hash=str(trace['checkpoint_sha256'].item())
        actual_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if stored_hash!=actual_hash:raise ValueError('Trace and checkpoint hashes differ')
        stored_manifest=str(trace['checkpoint_manifest_sha256'].item()) if 'checkpoint_manifest_sha256' in trace else ''
        actual_manifest=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if stored_manifest and stored_manifest!=actual_manifest:
            raise ValueError('Trace and checkpoint manifest hashes differ')
        for key in ('waffle_paper_policy_only','waffle_tracking_contract','waffle_action_contract',
                    'waffle_attention_contract','waffle_observation_contract','waffle_transport_contract'):
            value=trace[key].item() if key in trace else None
            expected=manifest.get(key,'raw_v1' if key=='waffle_transport_contract' else None)
            if value!=expected:raise ValueError('Trace and checkpoint contract differ: '+key)
        keys=('robot_node','temporal_edges','spatial_edges','visible_masks','detected_human_num')
        observations={key:np.asarray(trace['actor_'+key]).copy() for key in keys}
        resets=np.asarray(trace['actor_recurrent_reset'],dtype=bool)
        expected=np.asarray(trace['policy_latents'],dtype=np.float32)
        scenario=str(trace['scenario_id'].item())
    steps=len(expected)
    if steps<1 or expected.shape!=(steps,2) or resets.shape!=(steps,) or not resets[0]:
        raise ValueError('Invalid action or reset history')
    if any(len(value)!=steps or not np.isfinite(value).all() for value in observations.values()):
        raise ValueError('Invalid actor observations')
    old=sys.argv
    try:
        sys.argv=[old[0]];args=get_args()
    finally:sys.argv=old
    for key,value in manifest.items():
        if hasattr(args,key):setattr(args,key,value)
    args.num_processes=1;args.num_mini_batch=1;args.no_cuda=True;args.cuda=False
    obs_spaces={key:spaces.Box(-np.inf,np.inf,shape=value.shape[1:],dtype=np.float32)
                for key,value in observations.items()}
    action_space=spaces.Box(-np.inf,np.inf,shape=(2,),dtype=np.float32)
    model=Policy(obs_spaces,action_space,base='selfAttn_merge_srnn',base_kwargs=args).to('cpu')
    model.load_state_dict(load_weights(checkpoint,'cpu'),strict=True);model.eval()
    hidden={'human_node_rnn':torch.zeros(1,1,args.human_node_rnn_size),
            'human_human_edge_rnn':torch.zeros(1,1,args.human_human_edge_rnn_size)}
    outputs=[]
    with torch.no_grad():
        for t in range(steps):
            obs={key:torch.as_tensor(value[t])[None] for key,value in observations.items()}
            mask=torch.tensor([[0. if resets[t] else 1.]])
            _,action,_,hidden=model.act(obs,hidden,mask,deterministic=True)
            outputs.append(action[0].cpu().numpy())
    output=np.asarray(outputs);diff=np.abs(output-expected)
    result=dict(scenario_id=scenario,steps=steps,checkpoint_sha256=actual_hash,
                checkpoint_manifest_sha256=actual_manifest,manifest_verified=bool(stored_manifest),
                max_abs_latent_error=float(diff.max()),matched=bool(np.allclose(output,expected,rtol=1e-5,atol=1e-6)),
                note='CPU replay of saved actor inputs; does not replay Gazebo, perception or physical ROS.')
    if opts.output:publish_json(opts.output,result)
    print(json.dumps(result,indent=2))
    if not result['matched']:raise RuntimeError('Replayed actor actions differ from trace')

if __name__=='__main__':main()
