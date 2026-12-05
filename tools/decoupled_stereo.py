"""Latest-only workers and immutable, generation-checked safety snapshots.

No ROS subscriptions or actuators. Fast depth never calls a detector, ray cast
or planner. All timestamps retain their source clock domain.
"""
from dataclasses import dataclass, replace
from collections.abc import Mapping
import threading
import time
from types import MappingProxyType

import cv2
import numpy as np

from vessel_dataset import stereo_depth
from berth_path_demo import filtered_points
from mapped_stereo_support import supported_obstacles
from mapped_berth_geometry import obstacles_to_map
from mapped_reverse_planner import remaining_clearance
from stage_timing import recording,stage


def freeze(value):
    if isinstance(value,np.ndarray):
        if value.flags.writeable:
            value=value.copy();value.flags.writeable=False
        return value
    if isinstance(value,Mapping):
        return MappingProxyType({k:freeze(v) for k,v in value.items()})
    if isinstance(value,(list,tuple)):
        return tuple(freeze(v) for v in value)
    return value


def plain(value):
    if isinstance(value,Mapping):
        return {k:plain(v) for k,v in value.items()}
    if isinstance(value,tuple):
        return [plain(v) for v in value]
    return value


@dataclass(frozen=True)
class Snapshot:
    kind:str
    generation:int
    source_stamp:float
    completed_mono:float
    epoch:int
    payload:object


class SnapshotStore:
    def __init__(self):
        self.lock=threading.Lock()
        self.epoch=0
        self.values={}
        self.request=0
        self.rejected=0

    def reset(self):
        with self.lock:
            self.epoch+=1;self.values.clear();self.request=0
            return self.epoch

    def get(self,kind):
        with self.lock:
            return self.values.get(kind)

    def view(self):
        with self.lock:
            return dict(self.values)

    def want_plan(self,generation):
        with self.lock:
            self.request=generation
            self.values.pop('proposal',None)

    def requested(self):
        with self.lock:
            return self.request

    def commit(self,snapshot):
        with self.lock:
            old=self.values.get(snapshot.kind)
            invalid=(snapshot.epoch!=self.epoch or (old is not None and
                (snapshot.generation<=old.generation or snapshot.source_stamp<old.source_stamp)))
            if snapshot.kind=='proposal':
                invalid |= snapshot.generation!=self.request
            if snapshot.kind=='validation':
                path=self.values.get('path')
                invalid |= path is None or snapshot.payload['path_generation']!=path.generation
            if invalid:
                self.rejected+=1
                return False
            self.values[snapshot.kind]=snapshot
            if snapshot.kind=='path':
                self.values.pop('validation',None)
            return True

    def progress(self,index,direction):
        with self.lock:
            path=self.values.get('path')
            if path:
                self.values['path']=replace(path,payload=freeze(dict(path.payload,index=index,direction=direction)))


class LatestWorker:
    """One running job plus at most one replaceable pending job."""
    def __init__(self,name,process,on_error):
        self.condition=threading.Condition()
        self.pending=None;self.stopped=False;self.busy=False
        self.submitted=self.replaced=self.completed=0
        self.process,self.on_error=process,on_error
        self.thread=threading.Thread(target=self.run,name=name,daemon=True)
        self.thread.start()

    def submit(self,job):
        with self.condition:
            if self.stopped:
                return
            self.replaced+=self.pending is not None
            self.pending=job;self.submitted+=1;self.condition.notify()

    def clear(self):
        with self.condition:
            self.pending=None

    def run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.stopped or self.pending is not None)
                if self.stopped:
                    return
                job,self.pending=self.pending,None;self.busy=True
            try:
                self.process(job)
            except Exception as exc:
                self.on_error(job,exc)
            finally:
                with self.condition:
                    self.busy=False;self.completed+=1

    def close(self):
        with self.condition:
            self.stopped=True;self.pending=None;self.condition.notify_all()
        self.thread.join()


def motion_gate(view,now,depth_limit=1.8):
    failed=[]
    for name in ('depth','validation'):
        item=view.get(name)
        if item is None:
            failed.append(name+'.missing')
        elif not 0<=now-item.source_stamp<=depth_limit:
            failed.append(name+'.source_stamp_age')
    path,validation=view.get('path'),view.get('validation')
    if path is None or validation is None or validation.payload['path_generation']!=path.generation:
        failed.append('validation.path_generation')
    if validation is not None and not validation.payload['safe']:
        failed.append('validation.unsafe')
    return failed


def safety_pwm(request,view,now,depth_limit=1.8):
    return [1500.]*4 if motion_gate(view,now,depth_limit) else request


class FastDepth:
    def __init__(self,store,depth_cfg,pc,camera,collision,epsilon,log):
        self.store,self.depth_cfg,self.pc,self.camera=store,depth_cfg,pc,camera
        self.collision,self.epsilon,self.log=collision,epsilon,log

    def __call__(self,job):
        began=time.monotonic()
        with recording() as times:
            with stage('image_conversion'):
                def bgr(image):
                    if isinstance(image,np.ndarray):
                        return image
                    value=np.frombuffer(image['data'],np.uint8).reshape(480,image['step'])[:,:640*3].reshape(480,640,3)
                    return cv2.cvtColor(value,cv2.COLOR_RGB2BGR) if image['encoding']=='rgb8' else value.copy()
                left,right=bgr(job['left']),bgr(job['right'])
            k=job['k']
            with stage('depth_disparity_computation'):
                millimetres,valid,disparity=stereo_depth(left,right,k[0,0],job['baseline'],self.depth_cfg)
                depth=millimetres.astype(np.float32)*.001
                depth[valid==0]=np.nan
            with stage('point_filtering'):
                good,_=filtered_points(depth,disparity,k,self.camera,self.pc)
                supported=supported_obstacles(depth,disparity,k,self.camera,self.pc,original_good=good)
                payload=dict(stamp=job['stamp'],yaw=job['yaw'],left=left,right=right,k=k,depth=depth,
                    good=good,raw_disparity=disparity,obstacles=supported['points'],obstacle_support=supported,
                    map_pose=job['pose'],warmup=job['warmup'])
                payload['map_obstacles']=obstacles_to_map(payload,job['pose']) if job['pose'] else None
            completed=time.monotonic()
            snapshot=Snapshot('depth',job['generation'],job['stamp'],completed,job['epoch'],freeze(payload))
            # Publish completion BEFORE path checking, without any slow-worker dependency.
            committed=self.store.commit(snapshot)
            path=self.store.get('path');localization=self.store.get('localization')
            checked=None
            collision=job.get('collision',self.collision)
            epsilon=job.get('epsilon',self.epsilon)
            if committed and path and collision and payload['map_obstacles'] is not None and localization:
                with stage('existing_path_collision_validation'):
                    checked=remaining_clearance(path.payload['plan'],path.payload['index'],collision,
                                                payload['map_obstacles'],self.pc,epsilon)
                    pose=localization.payload
                    hull=np.array([[*pose['position'][:2],pose['yaw']]])
                    current=collision.clearance(hull,payload['map_obstacles'])
                    map_current=collision.clearance(hull,np.empty((0,2)))
                    required=.25 if path.payload['direction']<0 else self.pc['safety_margin_m']
                    checked.update(current_hull_clearance_m=current,current_map_clearance_m=map_current,
                        safe=checked['safe'] and current+epsilon>=self.pc['safety_margin_m'] and map_current+epsilon>=required,
                        path_generation=path.generation,depth_generation=snapshot.generation,
                        localization_generation=localization.generation)
                    validation=Snapshot('validation',snapshot.generation,snapshot.source_stamp,
                                        time.monotonic(),snapshot.epoch,freeze(checked))
                    self.store.commit(validation)
        self.log(dict(worker='fast',generation=job['generation'],epoch=job['epoch'],source_stamp_s=job['stamp'],
            started_monotonic_s=began,depth_completion_monotonic_s=completed,completed_monotonic_s=time.monotonic(),
            stereo_pair_queue_delay_s=began-job['received_mono'],durations_s=times,warmup=job['warmup'],
            depth_committed=committed,path_generation=path.generation if path else None,validation=plain(checked)))
