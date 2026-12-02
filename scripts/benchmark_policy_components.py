"""Offline detector, GST and actor timing; no ROS or motor commands.

Detector input is a synthetic scan or a saved filtered Gazebo scan sequence;
GST history and actor inputs are derived from a saved Gazebo trace. The components are measured sequentially for a
bounded microbenchmark; this is not live end-to-end robot latency.
"""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
import numpy as np
import torch

from arguments import get_args
from crowd_nav.configs.config import Config
from rl.networks.model import Policy
from waffle_pi.checkpoints import check_gst_identity,gst_checkpoint_identity,load_gst_args,load_weights
from waffle_pi.command_contract import validate_policy_checkpoint
from waffle_pi.detector_engine import DetectorEngine
from waffle_pi.scan_geometry import ScanGeometry
from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv


class Box:
    def __init__(self,shape):self.shape=shape


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--detector-weights',type=Path,required=True)
    p.add_argument('--trace',type=Path,required=True)
    p.add_argument('--scans',type=Path,help='Optional map-filtered Gazebo scan sequence .npz')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--samples',type=int,default=50)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if not 1<=args.warmup<=100 or not 2<=args.samples<=1000:
        raise ValueError('Invalid timing sample counts')
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type not in ('cpu','cuda') or (device.type=='cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested timing device is unavailable')
    if device.type=='cuda':torch.cuda.set_device(device.index or 0)
    manifest_path=args.checkpoint.resolve().parent.parent/'run_args.json'
    manifest=json.loads(manifest_path.read_text())
    validate_policy_checkpoint(manifest,True,True)
    identity=gst_checkpoint_identity(Config.pred.model_dir)
    check_gst_identity(manifest.get('waffle_gst_identity'),identity,required=True)
    if digest(args.detector_weights)!=manifest.get('waffle_detector_sha'):
        raise ValueError('Detector weights differ from the checkpoint manifest')
    with np.load(args.trace,allow_pickle=False) as trace:
        keys=('robot_node','temporal_edges','spatial_edges','visible_masks','detected_human_num')
        arrays={k:np.asarray(trace['actor_'+k]).copy() for k in keys}
        positions=np.asarray(trace['observed_positions']).copy()
        visible=np.asarray(trace['observed_visible']).copy()
        trace_checkpoint=str(trace['checkpoint_sha256'].item()) if 'checkpoint_sha256' in trace else None
    steps=len(arrays['robot_node'])
    n=positions.shape[1]
    if steps<5 or n!=manifest['waffle_humans'] or any(len(x)!=steps for x in arrays.values()):
        raise ValueError('Expected a policy trace with at least five decisions and matching crowd capacity')
    obs_shapes={k:Box(v.shape[1:]) for k,v in arrays.items()}
    opts=get_args([])
    for key,value in manifest.items():
        if hasattr(opts,key):setattr(opts,key,value)
    opts.num_processes=1;opts.num_mini_batch=1;opts.waffle_paper_policy_only=True
    model=Policy(obs_shapes,Box((2,)),base='selfAttn_merge_srnn',base_kwargs=opts).to(device)
    model.load_state_dict(load_weights(args.checkpoint,device),strict=True)
    model.eval()
    gst_args=load_gst_args(Path(Config.pred.model_dir)/'checkpoint'/'args.pickle')
    gst=CrowdNavPredInterfaceMultiEnv(Config.pred.model_dir,device,gst_args,1,adjacent_mask=opts.gst_adjacent_mask)
    if args.scans:
        with np.load(args.scans,allow_pickle=False) as recorded:
            scans=np.asarray(recorded['scans'],dtype=np.float32).copy()
            angle_min=float(recorded['angle_min']);angle_step=float(recorded['angle_increment'])
            range_min=float(recorded['range_min']);range_max=float(recorded['range_max'])
        if scans.ndim!=2 or not len(scans):raise ValueError('Invalid recorded scan sequence')
        scan_description='map-filtered simulated Gazebo scan sequence'
    else:
        scans=np.full((1,360),2.,dtype=np.float32)
        for index in (30,90,180,270):scans[0,index:index+4]=1.
        angle_min=0.;angle_step=2*math.pi/360;range_min=.12;range_max=3.5
        scan_description='synthetic 360-ray scan'
    geometry=ScanGeometry.from_metadata(scans.shape[1],angle_min,angle_min+angle_step*(scans.shape[1]-1),angle_step)
    detector=DetectorEngine(str(args.detector_weights),'DR-SPAAM',str(device),1,.5,3.,geometry)
    history=np.transpose(positions[:5],(1,0,2))[None].astype(np.float32)
    history_mask=np.transpose(visible[:5],(1,0))[None,...,None].astype(np.float32)
    hidden={'human_node_rnn':torch.zeros(1,1,opts.human_node_rnn_size,device=device),
            'human_human_edge_rnn':torch.zeros(1,1,opts.human_human_edge_rnn_size,device=device)}
    masks=torch.zeros(1,1,device=device)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    timings=[];detection_counts=[]
    with torch.no_grad():
        for iteration in range(args.warmup+args.samples):
            step=iteration%steps
            if step==0:masks.zero_()
            if iteration and iteration%len(scans)==0:detector.reset()
            scan=scans[iteration%len(scans)]
            sync();t0=time.perf_counter()
            if np.isposinf(scan).all():
                detector.reset();detections=np.empty((0,2),dtype=np.float32)
            else:
                detections=detector.detect(scan,range_min,range_max)
            sync();t1=time.perf_counter()
            gst.forward(torch.as_tensor(history,device=device),torch.as_tensor(history_mask,device=device))
            sync();t2=time.perf_counter()
            obs={key:torch.as_tensor(value[step:step+1],device=device) for key,value in arrays.items()}
            _,action,_,hidden=model.act(obs,hidden,masks,deterministic=True)
            action[0].cpu().tolist();sync();t3=time.perf_counter();masks.fill_(1.)
            if iteration>=args.warmup:
                timings.append([t1-t0,t2-t1,t3-t2,t3-t0])
                detection_counts.append(len(detections))
    values=np.asarray(timings)*1000.
    def summary(x):
        return {'median_ms':float(np.median(x)),'p95_ms':float(np.quantile(x,.95)),
                'max_ms':float(np.max(x)),'over_250ms':int((x>250).sum())}
    import cv2
    cpu_model=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),platform.processor()) if Path('/proc/cpuinfo').is_file() else platform.processor()
    result={'schema':'waffle_offline_component_timing_v1','device':str(device),'cpu_model':cpu_model,
        'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        'torch_version':torch.__version__,'numpy_version':np.__version__,'opencv_version':cv2.__version__,
        'cuda_runtime':torch.version.cuda,'peak_cuda_allocated_bytes':int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,
        'threads':torch.get_num_threads(),'warmup':args.warmup,'samples':args.samples,
        'checkpoint_sha256':digest(args.checkpoint),'manifest_sha256':digest(manifest_path),
        'detector_sha256':digest(args.detector_weights),'gst_identity':identity,'trace_sha256':digest(args.trace),
        'trace_checkpoint_sha256':trace_checkpoint,
        'trace_checkpoint_matches_tested_weights':trace_checkpoint==digest(args.checkpoint),
        'detector_count_range':[min(detection_counts),max(detection_counts)],
        'sensor':scan_description,'scan_sequence_sha256':digest(args.scans) if args.scans else None,
        'actor_input':'saved Gazebo policy trace',
        'caveat':'Sequential component microbenchmark with repeated scan sequence; no ROS, TF, live sensing, map filtering, tracker, network or motor transport.',
        'detector':summary(values[:,0]),'gst':summary(values[:,1]),'actor':summary(values[:,2]),
        'sequential_components':summary(values[:,3])}
    with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
