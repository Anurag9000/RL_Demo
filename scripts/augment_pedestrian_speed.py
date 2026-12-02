"""Add slower training scenarios without changing held-out scenarios.

The factor is an explicit simulation hypothesis, not a measured human speed.
The original training scenarios remain present and equally represented. The
utility does not launch training or change robot control or policy behavior.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path


def augment(profile,source_sha256,scale):
    if profile.get('speed_augmentation') is not None:
        raise ValueError('Source profile is already speed augmented')
    if profile.get('schema')!='waffle_fidelity_v1' or profile.get('status')!='illustrative':
        raise ValueError('Speed augmentation requires an illustrative fidelity profile')
    if (isinstance(scale,bool) or not isinstance(scale,(int,float))
            or not math.isfinite(scale) or not 0 < scale < 1):
        raise ValueError('Speed scale must be finite and strictly between zero and one')
    scenarios=profile.get('scene',{}).get('scenarios')
    if not isinstance(scenarios,list) or not scenarios:
        raise ValueError('Profile requires an explicit scenario bank')
    existing=[]
    for scene in scenarios:
        if not isinstance(scene,dict) or not isinstance(scene.get('id'),str) or not scene['id']:
            raise ValueError('Scenarios need stable IDs')
        if scene.get('split') not in ('train','validation','test'):
            raise ValueError('Every scenario needs an explicit split')
        existing.append(scene['id'])
    if len(set(existing))!=len(existing):
        raise ValueError('Scenario IDs must be unique')
    out=copy.deepcopy(profile)
    originals=out['scene']['scenarios']
    clones=[]
    for scene in originals:
        if scene['split']!='train':
            continue
        clone=copy.deepcopy(scene)
        clone['id']=scene['id']+'__slow_'+format(scale,'.12g')
        people=clone.get('humans')
        if not isinstance(people,list) or not people:
            raise ValueError('Training scenarios require human entries')
        for human in people:
            speed=human.get('speed')
            if isinstance(speed,bool) or not isinstance(speed,(int,float)) or not math.isfinite(speed) or speed<0:
                raise ValueError('Human speeds must be finite and nonnegative')
            human['speed']=speed*scale
        clones.append(clone)
    if not clones or set(existing)&{x['id'] for x in clones} or len({x['id'] for x in clones})!=len(clones):
        raise ValueError('Missing training scenarios or augmented ID collision')
    originals.extend(clones)
    out['speed_augmentation']={'schema':'waffle_train_speed_augmentation_v1',
        'source_profile_sha256':source_sha256,'scale':scale,'original_training_scenarios':len(clones),
        'added_training_scenarios':len(clones),'selection':'one original and one slower copy per training case',
        'note':'Illustrative simulation hypothesis; no measured human speeds or performance claim.'}
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--scale',type=float,required=True)
    args=parser.parse_args()
    raw=args.source.read_bytes()
    profile=augment(json.loads(raw),hashlib.sha256(raw).hexdigest(),args.scale)
    # Serialize before creating the exclusive output so invalid metadata
    # cannot leave a partially written, apparently usable profile.
    payload=json.dumps(profile,indent=2,allow_nan=False)+'\n'
    with args.output.open('x') as stream:
        stream.write(payload)
    print(json.dumps(profile['speed_augmentation'],indent=2))


if __name__=='__main__':
    main()
