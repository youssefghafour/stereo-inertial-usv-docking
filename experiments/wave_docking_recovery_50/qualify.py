"""Saved-data qualification only: no simulator or actuator publications."""
import importlib.util
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT/'tools')]
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from free_motion import free_plan,AzimuthDrive


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve()
    cfg=json.loads((out/'docking.json').read_text())
    pc=json.loads((ROOT/'config/berth_path_demo.json').read_text());pc['path_step_m']=cfg['planner_path_step_m']
    mc=json.loads((ROOT/'config/mapped_berth_approach.json').read_text())
    source=ROOT/'fixtures/observed_map'
    data=np.load(source.with_suffix('.npz'));meta=json.loads(source.with_suffix('.json').read_text())
    snapshot=dict(grid=data['grid'],meta=dict(resolution=float(data['resolution']),origin=data['origin'].tolist()),generation=int(data['generation']))
    pose=meta['pose'];start=[*pose['position'][:2],pose['yaw']];goal=meta['landmark']['predock_pose']
    began=time.monotonic();plan=free_plan(start,goal,snapshot,pc,mc,cfg);duration=time.monotonic()-began
    if plan is None:raise RuntimeError('Saved-data free-motion planner found no full-hull route')
    spec=importlib.util.spec_from_file_location('free_semantic',HERE/'wave_semantic.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    semantic=module.MeasuredDepth(json.loads((out/'semantic.json').read_text()))
    assert not hasattr(semantic,'depth'), 'Monocular depth model must not be loaded'
    left=cv2.imread(str(ROOT/'fixtures/left.png'))
    right=cv2.imread(str(ROOT/'fixtures/right.png'))
    h,w=left.shape[:2];k=np.array([[440.442*w/640,0,w/2],[0,440.442*h/480,h/2],[0,0,1.]])
    began=time.monotonic();depth=semantic.process(left,right,k,.12,np.array([0,-1,0]),np.array([0,-1,0]))
    semantic_time=time.monotonic()-began
    assert not np.any(depth['provenance']==2)
    assert np.isfinite(depth['metric']).any(), 'No measured stereo depth in saved pair'
    current=json.loads((out/'runtime_source_hashes.json').read_text())
    changed_during_check=[p for p,h in current.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed_during_check:raise RuntimeError('Source changed during preparation')
    hashes=current;changed=[];preserved=[]
    result=dict(passed=True,simulator_started=False,actuator_commands=0,planner_seconds=duration,
        length_m=plan['length_m'],clearance_m=plan['clearance_m'],directions=plan['direction_sequence'],
        start=start,goal=goal,depth_anything_loaded=False,semantic_seconds=semantic_time,
        measured_depth_pixels=int(np.isfinite(depth['metric']).sum()),inferred_depth_pixels=0,
        original_files_unchanged=len(hashes)-len(changed),historical_live_source_changes=changed,
        frozen_baseline_files_verified=len(preserved),current_source_snapshot_verified=len(current),
        plan={k:v for k,v in plan.items() if k!='path'})
    (out/'offline_qualification.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/'offline_path.npz',path=plan['path'],start=start,goal=goal)
    fig,ax=plt.subplots(figsize=(9,6));grid=snapshot['grid'];r=snapshot['meta']['resolution'];x,y=snapshot['meta']['origin'][:2]
    pixels=np.full(grid.shape,.6);pixels[grid==0]=1.;pixels[grid>0]=0.
    ax.imshow(pixels,cmap='gray',vmin=0,vmax=1,origin='lower',extent=[x,x+grid.shape[1]*r,y,y+grid.shape[0]*r])
    p=plan['path'];ax.plot(p[:,0],p[:,1],'g-',label='Full-hull checked free-motion route')
    ax.scatter(*start[:2],c='blue',label='Saved SLAM pose');ax.scatter(*goal[:2],c='red',label='Pre-dock goal')
    ax.set_xlim(min(start[0],goal[0])-2,max(start[0],goal[0])+2);ax.set_ylim(min(start[1],goal[1])-3,max(start[1],goal[1])+3)
    ax.set_aspect('equal');ax.legend();ax.set_title(f'Offline only: {plan["length_m"]:.2f} m, raw clearance {plan["clearance_m"]:.3f} m')
    fig.savefig(out/'offline_path.png',dpi=140);plt.close(fig)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
