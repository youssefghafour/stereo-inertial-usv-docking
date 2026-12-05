#!/usr/bin/env python3
"""Staged extension of the existing continuous Mock SLAM experiment.

Reuses native stereo, GPS control, pose provider, map accumulator, signed planner,
full hull checker, pure pursuit, PWM mixer and startup/shutdown. No runtime
clearance/freshness/progress abort layer is introduced.
"""
import copy
import json
import math
import time

import cv2
import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path as RosPath
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

from continuous_mock_approach import ContinuousApproach, ROOT, main, json_value
from decoupled_stereo import freeze, plain
from gps_imu_quay_approach import Approach, force_pwm
from vessel_berth_approach import forward_pwm
from mapped_reverse_control import signed_pursuit, reverse_pwm
from incremental_mock_mapping import plan_local, LocalCollision
from mapped_reverse_planner import assemble, self_intersects
from full_mock_docking_geometry import (PHASES, VisualLandmark, NeutralHold, goal_metrics,
    goal_position_reached, start_entry_submap, fused_observed_maps, refine_entry,
    find_coarse_gap, seeded_refinement, predock_aligned)
from mock_docking_maps import MapEvidenceWriter
from vessel_dataset import atomic_json


MOTION_ZERO_MPS = .001


def car_like_command(speed_command, speed, curvature, yaw_rate, ac, rc):
    """A signed longitudinal command; no differential turn when stopped."""
    if abs(speed_command)<=MOTION_ZERO_MPS:
        return [1500.]*4,0.,0.
    curvature=max(-.5,min(.5,curvature))
    if speed_command>0:
        speed_command=min(speed_command,ac['maximum_forward_speed_mps'])
        pwm=forward_pwm(speed_command,speed,curvature,yaw_rate,ac)
    else:
        speed_command=-min(-speed_command,rc['maximum_reverse_speed_mps'])
        pwm=reverse_pwm(speed_command,speed,curvature,yaw_rate,ac,rc,force_pwm)
    yaw_command=0.
    if speed*speed_command>0 and abs(speed)>=.03 and pwm[0]!=pwm[2]:
        yaw_command=math.copysign(min(abs(speed),abs(speed_command)),speed_command)*curvature
    return pwm,speed_command,yaw_command


def gps_arc_command(position, velocity, yaw_ned, yaw_rate_ned, goal, ac, rc):
    delta=np.asarray(goal)-position;distance=float(np.linalg.norm(delta))
    error=math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw_ned),math.cos(math.atan2(delta[1],delta[0])-yaw_ned))
    speed=float(np.dot(velocity,[math.cos(yaw_ned),math.sin(yaw_ned)]))
    cruise=ac.get('gps_cruise_speed_mps',.25)
    demand=0. if distance<=.16 else min(cruise,.30*distance)*max(.2,max(0.,math.cos(error))**2)
    curvature=(-math.copysign(.5,error) if abs(error)>math.pi/2 else
               max(-.5,min(.5,-2*math.sin(error)/max(ac['lookahead_m'],distance))))
    # Keep the original GPS speed/force caps, using the proven car-like mixer.
    limits=dict(ac,maximum_forward_speed_mps=cruise,maximum_force_per_thruster_n=ac.get('gps_maximum_force_per_thruster_n',3.))
    pwm,demand,yaw_command=car_like_command(demand,speed,curvature,-yaw_rate_ned,limits,rc)
    return pwm,demand,yaw_command,speed


def plan_staged(start, gate, internal, snapshot, pc, mc, cfg):
    first=plan_local(start,gate,snapshot,pc,mc,cfg)
    if first is None:return None
    remaining=dict(cfg,maximum_reverse_distance_m=max(0.,cfg['maximum_reverse_distance_m']-first['reverse_distance_m']))
    second=plan_local(gate,internal,snapshot,pc,mc,remaining)
    if second is None:return None
    parts=[]
    for item in (first,second):
        for segment in item['segments']:
            parts.append((segment['direction'],item['path'][segment['start_index']:segment['end_index']+1],segment['label']))
    route=assemble(parts,first['word']+'/'+second['word'])
    if route['gear_changes']>2 or route['direction_sequence'].count(-1)>1 or self_intersects(route['path']):
        return None
    clearance=LocalCollision(snapshot,pc,mc).clearance(route['path'])
    if clearance+cfg['numerical_epsilon_m']<cfg['forward_clearance_m']:return None
    route.update(length_m=first['length_m']+second['length_m'],
        curvature_per_m=max(first['curvature_per_m'],second['curvature_per_m']),clearance_m=clearance,
        unknown_hull_fraction=max(first['unknown_hull_fraction'],second['unknown_hull_fraction']),
        reverse_distance_m=first['reverse_distance_m']+second['reverse_distance_m'],cost=first['cost']+second['cost'],
        gate_crossing_pose=gate,internal_dock_pose=internal,map_generation=snapshot['generation'])
    return route


def plan_post_approach(start,target,goal,snapshot,pc,mc,cfg):
    """Pass the existing alignment pose continuously before heading to the gap."""
    from post_pair_progress import outside_distance
    if outside_distance(dict(position=start[:2]),target['coarse_gap'])>cfg['predock_standoff_m']:
        return plan_staged(start,target['predock_pose'],goal,snapshot,pc,mc,cfg)
    return plan_local(start,goal,snapshot,pc,mc,cfg)


class FullMockDocking(ContinuousApproach):
    def __init__(self,output,model,cfg,evidence):
        super().__init__(output,model,cfg,evidence)
        self.landmarks=VisualLandmark(cfg,self.pc)
        self.entry_map=None;self.entry_points=np.empty((0,2));self.entry_start=None
        self.entry_observations=0;self.geometry=None;self.geometry_reason=None
        self.goal_pose=None;self.goal_epoch=0;self.route_leg='predock';self.gate_crossed=False
        self.predock_hold=NeutralHold();self.final_hold=NeutralHold()
        self.phase_history=[];self.phase_enter_stamp=None
        self.predock_arrival=None;self.gate_crossing=None;self.final_metrics=None
        self.last_geometry_submit=-math.inf;self.last_image_capture=-math.inf
        self.last_periodic=-math.inf;self.last_trajectory=-math.inf
        self.trajectory=[];self.trajectory_phases=[];self.captured=set()
        self.association_discarded=0;self.association_completed=0;self.association_accepted=0
        self.association_latencies=[];self.png_errors=[]
        self.writer=MapEvidenceWriter(self.png_error)
        self.entry_map_pub=self.create_publisher(OccupancyGrid,'/selene/mock_slam/entry_submap',1)
        self.command_speed_mps=0.;self.command_yaw_rate=0.;self.command_speed_estimate=0.
        self.path_goal_epoch=-1;self.docking_stop_latched=False
        self.progress_drive=None
        if cfg.get('continuous_post_entry'):
            from post_pair_progress import ProfiledSurge
            self.progress_drive=ProfiledSurge(ROOT/'data/vehicle_assets/drones/selene.scn',cfg)
        self.full_ready=True

    def publish(self,pwm):
        if all(v==1500. for v in pwm):
            self.command_speed_mps=0.;self.command_yaw_rate=0.
            if getattr(self,'progress_drive',None) is not None:
                self.progress_drive.step(0.,0.,0.,0.,self.now())
        super().publish(pwm)

    def gps_car_like(self):
        if self.progress_drive and self.start_stamp is not None and self.now()-self.start_stamp<self.cfg.get('departure_settle_s',0.):
            # Initialise the physical azimuth joints and gravity datum before thrust.
            self.publish([1500.]*4);return
        fresh=time.monotonic()-self.gps_wall<.5 and time.monotonic()-self.imu_wall<.5
        if self.progress_drive:
            # Simulator sensor ages belong to ROS time, not slowed wall time.
            fresh=0<=self.now()-self.gps_stamp<.5 and 0<=self.now()-self.imu_stamp<.5
        if self.halted or not fresh or self.position is None or self.velocity is None:
            self.publish([1500.]*4);return
        if self.progress_drive:
            from post_pair_progress import progress_speed
            delta=np.asarray(self.goal)-self.position;yaw=self.yaw-self.heading
            error=math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),math.cos(math.atan2(delta[1],delta[0])-yaw))
            curvature=max(-.5,min(.5,-2*math.sin(error)/max(self.ac['lookahead_m'],float(np.linalg.norm(delta)))))
            speed=float(np.dot(self.velocity,[math.cos(yaw),math.sin(yaw)]))
            demand,force_limit=progress_speed(math.dist(self.position,self.cfg['coarse_region_site_xy']),1,self.cfg,self.ac,self.rc,gps=True)
            pwm,self.command_speed_mps,self.command_yaw_rate=self.progress_drive.step(demand,speed,curvature,-self.yaw_rate,self.now(),force_limit)
            self.command_speed_estimate=speed;self.publish(pwm);return
        pwm,self.command_speed_mps,self.command_yaw_rate,self.command_speed_estimate=gps_arc_command(
            self.position,self.velocity,self.yaw-self.heading,self.yaw_rate,self.goal,self.ac,self.rc)
        self.publish(pwm)

    def png_error(self,error):
        self.png_errors.append(repr(error));self.evidence.write('map_png_error',error=repr(error))

    def transition(self,phase,now):
        old=self.phase
        if phase==old and self.phase_history:return
        if self.phase_history and PHASES.index(phase)!=PHASES.index(old)+1:
            raise ValueError(f'Invalid phase progression {old} -> {phase}')
        self.phase=phase;self.phase_enter_stamp=now
        row=dict(phase=phase,stamp_s=now,elapsed_s=now-self.start_stamp)
        self.phase_history.append(row);self.evidence.write('phase_enter',**row)
        self.get_logger().info('Phase '+phase)
        if phase=='MOCK_SLAM_OVERLAP':self.capture('maps/accumulated_at_activation',now)
        elif phase=='COARSE_PRE_DOCK_PLANNING':
            target=self.landmarks.target()
            goal=([*target['coarse_gap']['entrance_centre'],target['coarse_gap']['inward_heading_rad']]
                  if self.progress_drive else target['predock_pose'])
            self.set_goal(goal,'predock')
            self.capture('maps/accumulated_at_berth_lock',now)
        elif phase=='ENTRY_MAPPING':
            self.entry_map=start_entry_submap(self.cfg,now);self.entry_start=now
            self.entry_observations=0;self.entry_points=np.empty((0,2))
            self.capture('maps/accumulated_at_pre_dock',now)
            self.capture('entry_maps/entry_submap_initial',now,entry=True)
        elif phase=='INTERNAL_ENTRY_PLANNING':
            self.set_goal(self.geometry['internal_dock_pose'],'gate_crossing')
            self.capture('maps/accumulated_before_entry',now)
        elif phase=='INTERNAL_DOCKING':
            self.capture('entry_maps/entry_submap_before_gate_crossing',now,entry=True)

    def set_goal(self,goal,leg):
        self.goal_pose=list(goal);self.route_leg=leg;self.goal_epoch+=1
        if not (self.progress_drive and leg=='gate_crossing' and self.path is not None):
            self.path=None;self.path_index=self.segment_index=0
        self.last_plan_submit=-math.inf

    def localisation(self,msg):
        old=self.pose
        super().localisation(msg)
        if (old is not None and self.pose is not old and
                self.phase in ('PRE_DOCK_ALIGNMENT','ENTRY_MAPPING','ENTRANCE_GEOMETRY_REFINEMENT',
                               'INTERNAL_ENTRY_PLANNING','INTERNAL_DOCKING') and self.pose['forward_speed_mps']<-.005):
            self.reverse_travel+=math.dist(old['position'][:2],self.pose['position'][:2])

    def schedule_association(self,data):
        job=freeze(dict(data,activation_stamp=self.trigger['stamp_s'],map_generation=data['snapshot']['generation'],
                        enqueue_mono=time.monotonic(),enqueue_ros=self.now(),phase_at_enqueue=self.phase))
        with self.detect_worker.condition:
            replaced=self.detect_worker.pending
            self.detect_worker.submit(job)
        if replaced is not None:
            self.association_discarded+=1
            self.evidence.write('association_discard',reason='replaced_pending_by_newer_snapshot',
                source_stamp_s=replaced['rgb_stamp'],measured_age_s=self.now()-replaced['rgb_stamp'],
                replacement_source_stamp_s=job['rgb_stamp'],phase=self.phase)
        self.evidence.write('association_submit',source_stamp_s=job['rgb_stamp'],depth_stamp_s=job['depth_stamp'],
            pose_stamp_s=job['pose']['stamp_s'],map_generation=job['map_generation'],enqueue_mono=job['enqueue_mono'],phase=self.phase)

    def on_depth_snapshot(self,data):
        with self.lock:
            if self.entry_map is not None and data['source']>self.entry_map.activation_stamp:
                if self.entry_map.integrate(data['camera'][:2],data['points'],data['source']):
                    self.entry_observations+=1
                    self.entry_points=np.unique(np.round(np.vstack((self.entry_points,data['points']))/.05),axis=0)*.05
                    self.evidence.write('entry_map_update',phase=self.phase,source_stamp_s=data['source'],
                        generation=self.entry_map.generation,observed_area_m2=self.entry_map.statistics()['observed_area_m2'])

    def detection_job(self,job):
        start=time.monotonic();start_ros=self.now()
        prediction=self.model.predict(source=job['left'].copy(),imgsz=640,conf=self.pc['confidence_threshold'],
            iou=self.pc['nms_iou'],max_det=100,device='cpu',verbose=False,save=False)[0]
        inference=time.monotonic()-start
        detections=[dict(index=i,class_name=self.model.names[int(b.cls.item())],confidence=float(b.conf.item()),
                         xyxy=b.xyxy[0].cpu().tolist()) for i,b in enumerate(prediction.boxes)]
        association_start=time.monotonic()
        with self.lock:
            decision=self.landmarks.observe(detections,job,self.now())
            target=self.landmarks.target()
            if decision.get('discard_reason'):
                self.association_discarded+=1
            else:
                self.association_accepted+=1
                self.seen_after_lock+=int(decision.get('matched',False))
                self.persistent_cycles+=int(target is not None and not decision.get('matched',False))
                self.out_of_view_cycles+=int(target is not None and not decision.get('in_image',False))
            self.association_completed+=1
            landmarks=copy.deepcopy(self.landmarks.items)
        finish=time.monotonic();finish_ros=self.now()
        timings=dict(enqueue_mono=job['enqueue_mono'],start_mono=start,finish_mono=finish,
            queue_wait_s=start-job['enqueue_mono'],inference_s=inference,
            association_s=finish-association_start,total_worker_s=finish-start,
            end_to_end_source_age_s=finish_ros-job['rgb_stamp'])
        self.association_latencies.append(timings)
        self.evidence.write('visual_association',phase=self.phase,phase_at_enqueue=job['phase_at_enqueue'],
            source_stamp_s=job['rgb_stamp'],depth_stamp_s=job['depth_stamp'],pose_at_capture=plain(job['pose']),
            calibration_k=job['k'],baseline_m=.12,map_generation=job['map_generation'],
            start_ros=start_ros,finish_ros=finish_ros,detections=detections,decision=decision,timings=timings,
            landmark=target)
        if decision.get('discard_reason'):
            self.evidence.write('association_discard',reason=decision['discard_reason'],phase=self.phase,
                source_stamp_s=job['rgb_stamp'],measured_age_s=finish_ros-job['rgb_stamp'],details=decision)
        self.landmark_pub.publish(String(data=json.dumps(landmarks,default=json_value)))
        image=prediction.plot()
        if target:cv2.putText(image,target['berth_id']+' | persistent visual target',(10,28),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),2)
        msg=Image(height=480,width=640,encoding='bgr8',step=1920,data=image.tobytes())
        msg.header.stamp=self.get_clock().now().to_msg();msg.header.frame_id='selene/StereoLeft'
        self.image_pub.publish(msg)
        cv2.imwrite(str(self.output/'latest_annotated.png'),image)
        if target and not (self.output/'selected_rgb.png').exists():
            cv2.imwrite(str(self.output/'selected_rgb.png'),job['left']);cv2.imwrite(str(self.output/'selected_annotated.png'),image)
            np.savez_compressed(self.output/'selected_metric_depth.npz',depth=job['depth'],good=job['good'],k=job['k'],
                                rgb_stamp=job['rgb_stamp'],depth_stamp=job['depth_stamp'])
            atomic_json(self.output/'selected_capture.json',dict(pose=plain(job['pose']),landmark=target,decision=decision))

    def planning_job(self,job):
        began=time.monotonic()
        if job['kind']=='coarse_gap':
            gap,audit=find_coarse_gap(job['snapshot'],job['target'],self.cfg)
            with self.lock:
                if gap is not None and self.phase=='VISUAL_BERTH_SELECTION' and not self.landmarks.target().get('coarse_gap'):
                    self.landmarks.set_gap(gap)
                    self.evidence.write('map_gap_locked',stamp_s=self.now(),gap=copy.deepcopy(gap),
                        localization_source=self.cfg.get('localisation_description','/localization/odometry (ideal MockSlamPoseProvider)'))
            self.evidence.write('coarse_gap_localization',phase=self.phase,gap=gap,diagnostics=audit,
                map_generation=job['snapshot']['generation'],source_stamp_s=job['snapshot']['source_stamp'])
            return
        if job['kind']=='geometry':
            if self.cfg.get('target_mode')=='post_pair':
                from post_pair_docking import refine_post_pair
                geometry,reason,diagnostics=refine_post_pair(job['snapshot'],job['entry_snapshot'],job['target'],self.cfg,self.mc)
            else:
                geometry,reason,diagnostics=seeded_refinement(job['snapshot'],job['entry_snapshot'],job['target'],self.cfg,self.mc)
            with self.lock:
                if self.phase=='ENTRANCE_GEOMETRY_REFINEMENT' and geometry is not None and self.geometry is None:
                    self.geometry=geometry;self.landmarks.refine(geometry)
                self.geometry_reason=reason
            self.evidence.write('geometry_refinement',phase=self.phase,source_stamp_s=job['snapshot']['source_stamp'],
                entry_generation=job['entry_snapshot']['generation'],geometry=geometry,reason=reason,
                boundary_diagnostics=diagnostics,duration_s=time.monotonic()-began)
            return
        inside=False;plan=None
        if self.progress_drive and job['geometry'] is not None:
            from post_pair_progress import outside_distance,plan_inside_standoff
            inside=outside_distance(dict(position=job['start'][:2]),job['geometry'])<=0
            if inside:plan=plan_inside_standoff(job['start'],job['geometry'],job['snapshot'],self.pc,self.mc,job['planner_cfg'])
        if plan is not None:pass
        elif self.progress_drive and job['leg']=='predock':
            plan=plan_post_approach(job['start'],job['target'],job['goal'],job['snapshot'],self.pc,self.mc,job['planner_cfg'])
        elif job['leg']=='gate_crossing' and not inside:
            plan=plan_staged(job['start'],job['geometry']['gate_crossing_pose'],job['goal'],job['snapshot'],self.pc,self.mc,job['planner_cfg'])
        else:
            plan=plan_local(job['start'],job['goal'],job['snapshot'],self.pc,self.mc,job['planner_cfg'])
        accepted=False
        with self.lock:
            self.replan_completions+=1
            if (plan is not None and job['request']>self.last_plan_committed and job['epoch']==self.goal_epoch and
                    (not self.reverse_completed or plan['reverse_distance_m']<=1e-9) and
                    job['target']['berth_id']==self.landmarks.locked_id and not self.done and self.phase!='GOAL_HOLD'):
                self.path_generation+=1;self.last_plan_committed=job['request'];self.path=plan
                self.path_goal_epoch=job['epoch']
                self.path_index=self.segment_index=0;self.accepted_plans+=1
                self.direction_sequences.append(plan['direction_sequence']);accepted=True
        self.evidence.write('replan',phase=self.phase,requested_phase=job['phase'],route_leg=job['leg'],request=job['request'],
            goal_epoch=job['epoch'],source_stamp_s=job['pose_stamp'],map_generation=job['snapshot']['generation'],
            entry_generation=job['snapshot'].get('entry_generation'),accepted=accepted,plan=plan,
            duration_s=time.monotonic()-began,reason=None if plan else 'existing_full_hull_kinematic_planner_found_no_feasible_candidate')
        if accepted:
            msg=RosPath();msg.header.stamp=self.get_clock().now().to_msg();msg.header.frame_id='map'
            for x,y,yaw in plan['path']:
                p=PoseStamped(header=msg.header);p.pose.position.x=float(x);p.pose.position.y=float(y)
                p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2);msg.poses.append(p)
            self.path_pub.publish(msg)

    def schedule_plan(self,now):
        if self.pose is None or self.goal_pose is None or now-self.last_plan_submit<self.cfg['replan_period_s']:return
        self.last_plan_submit=now;self.replan_requests+=1
        snapshot=fused_observed_maps(self.local_map.snapshot(),self.entry_map.snapshot() if self.entry_map else None)
        self.plan_worker.submit(dict(kind='path',request=self.replan_requests,epoch=self.goal_epoch,phase=self.phase,
            leg=self.route_leg,start=np.array([*self.pose['position'][:2],self.pose['yaw']]),pose_stamp=self.pose['stamp_s'],
            goal=list(self.goal_pose),target=self.landmarks.target(),geometry=copy.deepcopy(self.geometry),snapshot=snapshot,
            planner_cfg=dict(self.cfg,maximum_reverse_distance_m=
                             (0. if self.reverse_completed else max(0.,self.cfg['maximum_reverse_distance_m']-self.reverse_travel)))))

    def internal_goal_reached(self, metrics):
        if self.cfg.get('continuous_post_entry'):
            from post_pair_progress import outside_distance,wall_gap
            if self.docking_stop_latched:return True
            if self.geometry is None or self.pose is None:return False
            inside=outside_distance(self.pose,self.geometry)<=0
            gap=wall_gap(self.pose,self.geometry,self.mc['hull_half_length_m'],self.pc['hull_half_width_m'])
            self.docking_stop_latched=inside and gap<=self.cfg['desired_final_bow_gap_m']
            return self.docking_stop_latched
        return (metrics['position_error_m']<=self.cfg.get('internal_goal_position_tolerance_m',.30) and
                metrics['heading_error_deg']<=self.cfg.get('internal_goal_heading_tolerance_deg',10.))

    def track(self,now):
        pose=self.pose
        if pose is None or self.path is None:
            self.publish([1500.]*4);return
        metrics=goal_metrics(pose,self.goal_pose)
        if self.progress_drive and self.phase=='PRE_DOCK_ALIGNMENT':
            from post_pair_progress import outside_distance
            target=self.landmarks.target()
            if outside_distance(pose,target['coarse_gap'])<=self.cfg['predock_standoff_m']:
                self.predock_arrival=dict(stamp_s=now,pose=copy.deepcopy(pose),
                    metrics=goal_metrics(pose,target['predock_pose']),neutral_hold_s=0.,
                    transition_rule='moving waypoint crossing; no position/heading acceptance gate')
                self.evidence.write('predock_arrival',**self.predock_arrival)
                self.transition('ENTRY_MAPPING',now)
        self.metrics.update(final_position_error_m=metrics['position_error_m'],final_heading_error_deg=metrics['heading_error_deg'],final_speed_mps=metrics['speed_mps'])
        aligned=((self.phase=='INTERNAL_DOCKING' and self.internal_goal_reached(metrics)) if self.progress_drive else
                 (predock_aligned(metrics,self.cfg) if self.phase=='PRE_DOCK_ALIGNMENT' else self.internal_goal_reached(metrics)))
        if aligned:
            self.publish([1500.]*4)
            hold=self.predock_hold if self.phase=='PRE_DOCK_ALIGNMENT' else self.final_hold
            hold.update(now,metrics,self.actual_pwm,aligned=aligned)
            if self.phase=='PRE_DOCK_ALIGNMENT' and hold.duration>=self.cfg['predock_hold_s']:
                self.predock_arrival=dict(stamp_s=now,pose=copy.deepcopy(pose),metrics=metrics,neutral_hold_s=hold.duration)
                self.evidence.write('predock_arrival',**self.predock_arrival)
                self.transition('ENTRY_MAPPING',now)
            elif self.phase=='INTERNAL_DOCKING' and metrics['speed_mps']<.05:
                self.transition('GOAL_HOLD',now)
            return
        (self.predock_hold if self.phase=='PRE_DOCK_ALIGNMENT' else self.final_hold).update(now,metrics,self.actual_pwm,aligned=aligned)
        with self.lock:
            path=self.path;segment=path['segments'][self.segment_index]
            at_cusp=math.dist(pose['position'][:2],path['path'][segment['end_index'],:2])<=self.rc['cusp_position_tolerance_m']
            if self.progress_drive:
                from post_pair_progress import crossed_segment_end
                at_cusp=crossed_segment_end([*pose['position'][:2],pose['yaw']],path['path'],segment,self.rc['cusp_position_tolerance_m'])
            if self.segment_index+1<len(path['segments']) and at_cusp:
                self.evidence.write('segment_end_crossed',stamp_s=now,path_generation=self.path_generation,
                    segment=self.segment_index,pose=copy.deepcopy(pose),endpoint=path['path'][segment['end_index']].tolist())
                self.segment_index+=1;segment=path['segments'][self.segment_index]
            values=signed_pursuit(path['path'],np.array([*pose['position'][:2],pose['yaw']]),self.path_index,
                segment,self.ac['lookahead_m'],self.pc['path_step_m'],self.cfg['controller_curvature_per_m'])
            self.path_index=values['index'];direction=segment['direction']
        if direction!=self.active_direction:
            if self.gear_stop.start is None:self.gear_stop.begin(now,time.monotonic())
            self.publish([1500.]*4)
            gate=self.gear_stop.update(now,time.monotonic(),pose['speed_mps'],self.actual_pwm)
            self.evidence.write('gear_neutral',phase=self.phase,stamp_s=now,next_direction=direction,**gate)
            # Retain the physical neutral dwell; no timeout/progress abort is enabled.
            if pose['speed_mps']<.05 and self.actual_pwm==[1500.]*4 and gate['neutral_s']>=self.rc['gear_neutral_hold_s']:
                if self.active_direction<0 and direction>0:self.reverse_completed=True
                self.active_direction=direction;self.gear_stop.start=None
        else:
            if self.progress_drive:
                from post_pair_progress import progress_speed,outside_distance
                demand,force_limit=progress_speed(outside_distance(pose,self.landmarks.target()['coarse_gap']),
                    direction,self.cfg,self.ac,self.rc)
                pwm,self.command_speed_mps,self.command_yaw_rate=self.progress_drive.step(demand,
                    pose['forward_speed_mps'],values['commanded_curvature_per_m'],-self.yaw_rate,now,force_limit)
            else:
                limit=self.cfg['internal_speed_mps'] if self.phase=='INTERNAL_DOCKING' else self.ac['cruise_speed_mps']
                demand=min(limit,.25*metrics['position_error_m'])
                if values['saturated']:demand*=.5
                signed_demand=-min(.10,demand) if direction<0 else demand
                pwm,self.command_speed_mps,self.command_yaw_rate=car_like_command(signed_demand,pose['forward_speed_mps'],
                    values['commanded_curvature_per_m'],-self.yaw_rate,self.ac,self.rc)
            self.command_speed_estimate=pose['forward_speed_mps']
            self.publish(pwm)
        self.metrics['max_cross_track_m']=max(self.metrics['max_cross_track_m'],values['cross_track_error_m'])
        self.metrics['max_heading_error_deg']=max(self.metrics['max_heading_error_deg'],abs(values['heading_error_deg']))
        self.evidence.write('tracking',phase=self.phase,route_leg=self.route_leg,stamp_s=now,pose=pose,
            path_generation=self.path_generation,pwm=self.last_requested_pwm,metrics=metrics,**values)

    def tick(self):
        if not getattr(self,'full_ready',False):return
        began=time.monotonic();now=self.now()
        if now<=0:self.publish([1500.]*4);return
        if self.start_stamp is None:
            self.start_stamp=now;self.transition('GPS_APPROACH',now)
        if self.halted:self.reason,self.done='MANUAL_STOP',True
        if self.cfg['maximum_runtime_sim_s']>0 and now-self.start_stamp>=self.cfg['maximum_runtime_sim_s']:
            self.reason,self.done='EXPERIMENT_DURATION_COMPLETE',True
        if self.done:self.publish([1500.]*4);return
        with self.lock:
            if self.phase=='GPS_APPROACH' and self.position is not None:
                distance=math.dist(self.position,self.cfg['coarse_region_site_xy'])
                if distance<=self.cfg['gps_trigger_distance_m']:
                    self.active=True
                    self.trigger=dict(stamp_s=now,elapsed_s=now-self.start_stamp,gps_distance_m=distance,gps_position_site_xy=list(self.position))
                    self.local_map.activate(now);self.activation_pub.publish(Bool(data=True));self.rates.reset(now,time.monotonic())
                    self.evidence.write('gps_to_mock_slam_trigger',**self.trigger)
                    self.transition('MOCK_SLAM_OVERLAP',now)
            elif self.phase=='MOCK_SLAM_OVERLAP' and self.local_map.generation>0:
                self.transition('VISUAL_BERTH_SELECTION',now)
            elif self.phase=='VISUAL_BERTH_SELECTION' and self.landmarks.locked_id:
                if self.landmarks.target().get('coarse_gap'):
                    self.transition('COARSE_PRE_DOCK_PLANNING',now)
                elif now-self.last_geometry_submit>=1.:
                    self.last_geometry_submit=now
                    self.plan_worker.submit(dict(kind='coarse_gap',snapshot=self.local_map.snapshot(),target=self.landmarks.target()))
            elif self.phase=='COARSE_PRE_DOCK_PLANNING' and self.path is not None:
                self.transition('PRE_DOCK_ALIGNMENT',now)
            elif self.phase=='ENTRY_MAPPING':
                if self.entry_observations>=self.cfg['entry_mapping_observations'] and now-self.entry_start>=self.cfg['entry_mapping_hold_s']:
                    self.transition('ENTRANCE_GEOMETRY_REFINEMENT',now)
            elif self.phase=='ENTRANCE_GEOMETRY_REFINEMENT':
                if self.geometry is not None:self.transition('INTERNAL_ENTRY_PLANNING',now)
                elif now-self.last_geometry_submit>=1.:
                    self.last_geometry_submit=now
                    self.plan_worker.submit(dict(kind='geometry',points=self.entry_points.copy(),
                        snapshot=fused_observed_maps(self.local_map.snapshot(),self.entry_map.snapshot()),entry_snapshot=self.entry_map.snapshot(),
                        target=self.landmarks.target(),start=np.array([*self.pose['position'][:2],self.pose['yaw']])))
            elif (self.phase=='INTERNAL_ENTRY_PLANNING' and self.path is not None and
                  (not self.progress_drive or self.path_goal_epoch==self.goal_epoch)):
                self.transition('INTERNAL_DOCKING',now)
            from post_pair_progress import path_replanning_phase
            if path_replanning_phase(self.phase,self.progress_drive is not None):
                self.schedule_plan(now)
        if self.phase in PHASES[:3]:self.gps_car_like()
        elif self.phase=='COARSE_PRE_DOCK_PLANNING':self.publish([1500.]*4)
        elif (self.phase in ('PRE_DOCK_ALIGNMENT','INTERNAL_DOCKING') or
              self.progress_drive and self.phase in ('ENTRY_MAPPING','ENTRANCE_GEOMETRY_REFINEMENT','INTERNAL_ENTRY_PLANNING')):
            if self.phase=='INTERNAL_DOCKING' and not self.gate_crossed:
                offset=np.array(self.pose['position'][:2])-self.geometry['entrance_centre']
                inward=np.array(self.geometry['inward_centreline'])
                if float(np.dot(offset,inward))>=self.cfg['gate_crossing_depth_m']:
                    self.gate_crossed=True;self.route_leg='internal_entry';self.goal_epoch+=1
                    self.gate_crossing=dict(stamp_s=now,pose=copy.deepcopy(self.pose))
                    self.evidence.write('gate_crossed',**self.gate_crossing)
                    self.capture('entry_maps/entry_submap_during_entry',now,entry=True)
            self.track(now)
        elif self.phase=='GOAL_HOLD':
            self.publish([1500.]*4);self.final_metrics=goal_metrics(self.pose,self.goal_pose)
            self.final_hold.update(now,self.final_metrics,self.actual_pwm,aligned=self.internal_goal_reached(self.final_metrics))
            self.hold_since=self.final_hold.since
            if self.final_hold.duration>=self.cfg['goal_hold_s']:
                self.reason,self.done='INTERNAL_DOCKING_GOAL_HELD',True
        else:self.publish([1500.]*4)
        if now-self.last_trajectory>=.25:
            self.last_trajectory=now
            if self.pose:p=[*self.pose['position'][:2],self.pose['yaw'],now]
            elif self.position is not None:
                x,y=self.position;c,si=math.cos(self.heading),math.sin(self.heading)
                p=[si*x+c*y,c*x-si*y,math.pi/2-self.yaw,now]
            else:p=None
            if p:self.trajectory.append(p);self.trajectory_phases.append(self.phase)
        self.evidence.write('control',phase=self.phase,stamp_s=now,requested_pwm=self.last_requested_pwm,
            pose=self.pose,goal=self.goal_pose,route_leg=self.route_leg,path_generation=self.path_generation,
            commanded_speed_mps=self.command_speed_mps,commanded_yaw_rate=self.command_yaw_rate,
            longitudinal_speed_estimate_mps=self.command_speed_estimate,
            controller_duration_s=time.monotonic()-began,imu_yaw_ned_rad=self.yaw,imu_yaw_rate_enu=-self.yaw_rate)
        if now-self.last_stats>=1.:
            self.last_stats=now;self.save_progress(now)
        if now-self.last_periodic>=self.cfg['map_png_period_s'] and self.active:
            self.last_periodic=now
            self.capture(f'maps/accumulated_gen_{self.local_map.generation:04d}_time_{now-self.start_stamp:06.2f}',now)
            if self.entry_map:self.capture(f'entry_maps/entry_gen_{self.entry_map.generation:04d}_time_{now-self.start_stamp:06.2f}',now,entry=True)

    def capture(self,name,now,entry=False):
        if name in self.captured:return
        map_object=self.entry_map if entry else self.local_map
        if map_object is None:return
        self.captured.add(name)
        with self.lock:
            bundle=dict(snapshot=map_object.snapshot(),last_seen=map_object.last_seen.copy(),activation_stamp=map_object.activation_stamp,
                state=dict(result_label=self.cfg['label'],localisation_label=self.cfg.get('localisation_label','Mock-SLAM'),
                    phase=self.phase,map_kind='entry_submap' if entry else 'accumulated',elapsed_s=now-self.start_stamp,
                    trajectory=list(self.trajectory),trajectory_phases=list(self.trajectory_phases),pose=copy.deepcopy(self.pose),
                    landmark=self.landmarks.target(),goal_pose=copy.deepcopy(self.goal_pose),route_leg=self.route_leg,
                    plan=plain(freeze(self.path)) if self.path is not None else None))
        self.writer.submit(self.output/name,bundle)

    def save_progress(self,now):
        super().save_progress(now)
        if not getattr(self,'full_ready',False):return
        with self.lock:
            entry=self.entry_map.statistics() if self.entry_map else None
            target=self.landmarks.target()
        if entry:
            self.evidence.write('entry_map_growth',phase=self.phase,stamp_s=now,**entry)
            msg=OccupancyGrid();msg.header.frame_id='map';msg.header.stamp=self.get_clock().now().to_msg()
            msg.info.resolution=self.entry_map.resolution;msg.info.height,msg.info.width=self.entry_map.shape
            msg.info.origin.position.x,msg.info.origin.position.y=map(float,self.entry_map.origin);msg.info.origin.orientation.w=1.
            msg.data=self.entry_map.snapshot()['grid'].ravel().tolist();self.entry_map_pub.publish(msg)
        result=dict(label=self.cfg['label'],phase=self.phase,phase_history=self.phase_history,termination_reason=self.reason,
            gps_trigger=self.trigger,accumulated_map=self.local_map.statistics(),entry_map=entry,entry_started_at=self.entry_start,
            entry_observations=self.entry_observations,landmark=target,selected_id=self.landmarks.locked_id,
            association_jobs=dict(submitted=self.detect_worker.submitted,completed=self.association_completed,
                replaced=self.detect_worker.replaced,discarded=self.association_discarded,accepted=self.association_accepted),
            seen_cycles=self.seen_after_lock,outside_image_cycles=self.out_of_view_cycles,
            persistent_without_detection_cycles=self.persistent_cycles,
            replans=dict(requested=self.replan_requests,completed=self.replan_completions,accepted=self.accepted_plans),
            direction_sequences=self.direction_sequences,predock_arrival=self.predock_arrival,geometry=self.geometry,
            geometry_unavailable_reason=self.geometry_reason,gate_crossing=self.gate_crossing,final_metrics=self.final_metrics,
            final_hold_s=self.final_hold.duration,png_errors=self.png_errors,map_bundles=sorted(self.captured),
            success=bool(self.reason=='INTERNAL_DOCKING_GOAL_HELD' and self.gate_crossed and self.geometry is not None and
                         self.predock_arrival is not None and self.entry_observations>0 and self.final_hold.duration>=10.))
        atomic_json(self.output/'full_docking_summary.json',result)

    def close(self):
        super().close()
        now=self.now()
        self.capture('maps/accumulated_final',now)
        if self.entry_map:
            self.capture('entry_maps/entry_submap_final',now,entry=True)
            np.savez_compressed(self.output/'entry_submap.npz',grid=self.entry_map.snapshot()['grid'],
                last_seen=self.entry_map.last_seen,origin=self.entry_map.origin,resolution=self.entry_map.resolution,
                activation_stamp=self.entry_map.activation_stamp,generation=self.entry_map.generation)
        self.writer.close();self.save_progress(now)


if __name__=='__main__':
    main(FullMockDocking,'full_mock_slam_internal_docking.json')
