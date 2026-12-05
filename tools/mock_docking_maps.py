"""Headless, auditable occupancy-map PNGs for the staged Mock SLAM run."""
import json
import math
from pathlib import Path
import queue
import threading

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from decoupled_stereo import plain

LABEL = 'Continuous planning and control using incrementally revealed Mock SLAM mapping with ideal simulated pose.'


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def finite_metadata(value):
    if isinstance(value, dict): return {k: finite_metadata(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [finite_metadata(v) for v in value]
    if isinstance(value, (float,np.floating)) and not math.isfinite(value): return None
    return value


def save_map_bundle(stem, bundle):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png','.npz','.json'):
        if Path(str(stem)+suffix).exists():
            raise FileExistsError('Refusing to overwrite map evidence: '+str(stem))
    snapshot, state = bundle['snapshot'], finite_metadata(plain(bundle['state']))
    grid, seen = np.asarray(snapshot['grid']), np.asarray(bundle['last_seen'])
    meta = plain(snapshot['meta'])
    with Path(str(stem)+'.npz').open('xb') as f:
        np.savez_compressed(f, grid=grid, observation_timestamps=seen,
            resolution=meta['resolution'], origin=meta['origin'], generation=snapshot['generation'],
            source_stamp=snapshot['source_stamp'] if math.isfinite(snapshot['source_stamp']) else 0.,
            source_stamp_valid=math.isfinite(snapshot['source_stamp']), activation_stamp=bundle['activation_stamp'],
            trajectory=np.array(state.get('trajectory',[]),float).reshape(-1,4))
    label = state.get('result_label', LABEL)
    record = dict(label=label,map=dict(dimensions_cells=list(grid.shape[::-1]),resolution=meta['resolution'],
        origin=meta['origin'],generation=snapshot['generation'],source_stamp=snapshot['source_stamp'] if math.isfinite(snapshot['source_stamp']) else None,
        activation_stamp=bundle['activation_stamp'],occupancy_values=[-1,0,100],
        counts={name:int(np.count_nonzero(mask)) for name,mask in [('unknown',grid<0),('free',grid==0),('occupied',grid>0)]}),**state)
    with Path(str(stem)+'.json').open('x') as f:
        json.dump(record,f,indent=2,default=json_value,allow_nan=False)
    image=np.full(grid.shape,.60);image[grid==0]=1.;image[grid>0]=0.
    origin=np.asarray(meta['origin'][:2]);r=meta['resolution']
    fig,ax=plt.subplots(figsize=(10,8))
    ax.imshow(image,origin='lower',cmap='gray',vmin=0,vmax=1,
        extent=[origin[0],origin[0]+grid.shape[1]*r,origin[1],origin[1]+grid.shape[0]*r])
    trajectory=np.array(state.get('trajectory',[]))
    if len(trajectory):
        phases=state.get('trajectory_phases',['GPS_APPROACH']*len(trajectory))
        for is_gps,color,name in [(True,'darkorange','GPS/IMU overlap'),(False,'royalblue',state.get('localisation_label','Mock-SLAM')+' local-control trajectory')]:
            choose=np.array([p in ('GPS_APPROACH','MOCK_SLAM_OVERLAP','VISUAL_BERTH_SELECTION','COARSE_PRE_DOCK_PLANNING') for p in phases])==is_gps
            shown=trajectory[:,:2].copy();shown[~choose]=np.nan
            if choose.any():ax.plot(shown[:,0],shown[:,1],color=color,label=name)
    pose=state.get('pose')
    if pose:
        x,y=pose['position'][:2];angle=pose['yaw']
        ax.scatter(x,y,c='blue',s=45,label='Selene')
        ax.arrow(x,y,math.cos(angle),math.sin(angle),width=.035,color='blue',length_includes_head=True)
        for a in (angle-math.atan(320/440.44221455),angle+math.atan(320/440.44221455)):
            ax.plot([x,x+8*math.cos(a)],[y,y+8*math.sin(a)],color='deepskyblue',linestyle=':',alpha=.7)
    target=state.get('landmark')
    if target:
        q=target['coarse_position'];ax.scatter(*q[:2],marker='x',c='purple',s=80,
            label='Detected post-pair midpoint' if target.get('posts') else 'Raw YOLO coarse target')
        if target.get('posts'):
            posts=np.array([p['position'][:2] for p in target['posts']])
            ax.plot(posts[:,0],posts[:,1],'o-',color='darkorange',label='Locked post pair')
        p=target['predock_pose']
        if p is not None:ax.scatter(*p[:2],marker='*',c='green',s=110,label='Corrected pre-dock pose')
        gap=target.get('coarse_gap')
        if gap:
            c=np.array(gap['entrance_centre']);axis=np.array(gap['inward_centreline'])
            ax.scatter(*c,c='darkviolet',marker='o',s=60,label='Observed gap centre')
            for boundary in gap['boundaries']:
                tip=np.array(boundary['tip']);direction=np.array(boundary['outward'])
                end=tip-boundary['length_m']*direction
                ax.plot([tip[0],end[0]],[tip[1],end[1]],'r-',linewidth=2)
                ax.scatter(*tip,c='red',marker='s',label='Coarse boundary tips')
            ax.plot([c[0]-3*axis[0],c[0]+2*axis[0]],[c[1]-3*axis[1],c[1]+2*axis[1]],'m--',label='Saved gap centreline')
        geometry=target.get('geometry')
        if geometry:
            for key,color,name in [('entrance_centre','purple','Refined entrance'),('left_entrance_boundary','red','Left boundary'),('right_entrance_boundary','red','Right boundary'),('gate_crossing_pose','cyan','Gate crossing'),('internal_dock_pose','magenta','Internal goal')]:
                point=geometry[key];ax.scatter(*point[:2],c=color,s=55,label=name)
            e=np.array(geometry['entrance_centre']);d=np.array(geometry['inward_centreline'])
            ax.plot([e[0],e[0]+3*d[0]],[e[1],e[1]+3*d[1]],'m--',label='Entry centreline')
    plan=state.get('plan')
    if plan:
        path=np.array(plan['path'])
        for seg in plan['segments']:
            p=path[seg['start_index']:seg['end_index']+1]
            reverse=seg['direction']<0
            ax.plot(p[:,0],p[:,1],color='crimson' if reverse else 'limegreen',linewidth=2,
                    label='Reverse path' if reverse else 'Forward path')
    if pose:
        ax.set_xlim(min(-3,pose['position'][0]-8),max(21,pose['position'][0]+5))
        ax.set_ylim(min(-5,pose['position'][1]-10),max(20,pose['position'][1]+10))
    ax.set_aspect('equal')
    real_slam=state.get('localisation_label')=='Stereo/IMU SLAM'
    ax.set_xlabel('SLAM map x (m)' if real_slam else 'Map east (m)')
    ax.set_ylabel('SLAM map y (m)' if real_slam else 'Map north (m)')
    handles,labels=ax.get_legend_handles_labels();unique=dict(zip(labels,handles))
    if unique:ax.legend(unique.values(),unique.keys(),fontsize=7,loc='upper right')
    fig.suptitle(label,fontsize=9)
    ax.set_title(f'{state["phase"]} | {state["map_kind"]} generation {snapshot["generation"]} | t={state["elapsed_s"]:.2f}s\nUnknown grey; free white; occupied black',fontsize=10)
    fig.tight_layout();fig.savefig(Path(str(stem)+'.png'),dpi=130);plt.close(fig)


class MapEvidenceWriter:
    """One plotting thread; important phase captures are never overwritten."""
    def __init__(self, on_error):
        self.jobs=queue.Queue();self.on_error=on_error
        self.thread=threading.Thread(target=self.run,name='map_png_writer',daemon=True);self.thread.start()

    def submit(self,stem,bundle):
        self.jobs.put((stem,bundle))

    def run(self):
        while True:
            item=self.jobs.get()
            try:
                if item is None:return
                save_map_bundle(*item)
            except Exception as exc:self.on_error(exc)
            finally:self.jobs.task_done()

    def close(self):
        self.jobs.put(None);self.jobs.join();self.thread.join()
