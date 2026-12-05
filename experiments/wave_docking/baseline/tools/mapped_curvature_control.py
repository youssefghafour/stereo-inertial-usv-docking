"""Shared bounded pure pursuit and saturation watchdog for runtime/offline replay."""
from collections import deque
import math

import numpy as np


def limits(config, original_minimum_radius):
    hard=config['hard_curvature_per_m']
    fraction=config['planner_fraction_of_hard_limit']
    if (abs(hard-1/original_minimum_radius)>1e-12 or hard!=.5 or not 0<fraction<=.9 or
            not 0<config['saturation_speed_scale']<=1 or
            not 0<config['progress_window_s']<=config['saturation_timeout_s']):
        raise ValueError('Curvature configuration must preserve the hard limit and tracking reserve')
    return hard,hard*fraction


def pursuit(path,pose,previous_index,lookahead,step,hard):
    index=int(np.argmin(np.linalg.norm(path[previous_index:,:2]-pose[:2],axis=1)))+previous_index
    yaw=pose[2]
    local=(path[index:,:2]-pose[:2])@np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    look=local[min(len(local)-1,max(1,round(lookahead/step)))]
    raw=float(2*look[1]/max(.01,np.dot(look,look)))
    commanded=max(-hard,min(hard,raw))
    # Report true cross-track distance to the adjacent path segments, while
    # retaining the existing nearest-sample distance for its safety threshold.
    cross_track=math.inf
    for i in range(max(0,index-1),min(len(path)-1,index+1)):
        delta=path[i+1,:2]-path[i,:2]
        f=float(np.clip(np.dot(pose[:2]-path[i,:2],delta)/max(1e-12,np.dot(delta,delta)),0,1))
        cross_track=min(cross_track,float(np.linalg.norm(pose[:2]-(path[i,:2]+f*delta))))
    tracking=float(np.linalg.norm(path[index,:2]-pose[:2]))
    if not math.isfinite(cross_track):
        cross_track=tracking
    heading=math.degrees(math.atan2(math.sin(path[index,2]-yaw),math.cos(path[index,2]-yaw)))
    return dict(index=index,raw_curvature_per_m=raw,commanded_curvature_per_m=commanded,
                saturation_amount_per_m=abs(raw-commanded),saturated=abs(raw)>hard,
                cross_track_error_m=cross_track,tracking_error_m=tracking,
                heading_error_deg=heading,lookahead_heading_error_deg=math.degrees(math.atan2(look[1],look[0])),
                lookahead_local=look.tolist(),remaining_length_m=float(np.linalg.norm(np.diff(path[index:,:2],axis=0),axis=1).sum()))


class SaturationMonitor:
    def __init__(self,config):
        self.config=config
        self.start=None
        self.last_time=None
        self.history=deque()
        self.event_count=0
        self.total_duration=0.
        self.maximum_cross_track=0.
        self.maximum_heading=0.
        self.maximum_raw=0.
        self.maximum_commanded=0.

    def close(self,now):
        if self.start is not None:
            self.total_duration+=max(0,now-self.start)
            self.start=None
        self.history.clear()

    def update(self,now,values,active):
        c=self.config
        if self.last_time is not None and now<self.last_time:
            self.close(self.last_time)
        self.last_time=now
        if active:
            self.maximum_cross_track=max(self.maximum_cross_track,values['cross_track_error_m'])
            self.maximum_heading=max(self.maximum_heading,abs(values['heading_error_deg']))
            self.maximum_raw=max(self.maximum_raw,abs(values['raw_curvature_per_m']))
            self.maximum_commanded=max(self.maximum_commanded,abs(values['commanded_curvature_per_m']))
        if not active or not values['saturated']:
            self.close(now)
            return dict(continuous_saturation_s=0.,errors_decreasing=None,
                        cross_track_decreasing=None,heading_decreasing=None,persistent_saturation_abort=False)
        if self.start is None:
            self.start=now
            self.event_count+=1
        if not self.history or now>self.history[-1][0]:
            self.history.append((now,values['cross_track_error_m'],abs(values['heading_error_deg'])))
        while len(self.history)>2 and self.history[1][0]<now-c['progress_window_s']:
            self.history.popleft()
        duration=now-self.start
        available=now-self.history[0][0]>=.75*c['progress_window_s']
        dx=self.history[0][1]-values['cross_track_error_m']
        dh=self.history[0][2]-abs(values['heading_error_deg'])
        x_down=available and dx>=c['minimum_cross_track_progress_m']
        h_down=available and dh>=c['minimum_heading_progress_deg']
        # One error must improve without meaningful deterioration in the other.
        progress=available and (x_down or h_down) and dx>=-c['minimum_cross_track_progress_m'] and dh>=-c['minimum_heading_progress_deg']
        return dict(continuous_saturation_s=duration,errors_decreasing=bool(progress),
            cross_track_decreasing=bool(x_down),heading_decreasing=bool(h_down),
            cross_track_progress_m=dx,heading_progress_deg=dh,progress_window_available=available,
            persistent_saturation_abort=duration>=c['saturation_timeout_s'] and not progress)

    def summary(self,now):
        return dict(saturation_events=self.event_count,
            total_saturation_duration_s=self.total_duration+(max(0,now-self.start) if self.start is not None else 0),
            maximum_cross_track_error_m=self.maximum_cross_track,maximum_heading_error_deg=self.maximum_heading,
            maximum_raw_curvature_per_m=self.maximum_raw,maximum_commanded_curvature_per_m=self.maximum_commanded)
