#!/usr/bin/env python3
"""Wave phase/mapping coordinator; actuator control is a separate process."""
import copy
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'wave_docking'))
import wave_docking as previous
from std_msgs.msg import Bool, String
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from full_mock_docking_geometry import goal_metrics
from post_pair_progress import outside_distance
from free_motion import free_plan, validate_remaining_route
from single_docking_route import plan_complete_route
from drift_recovery import recovery_decision
from decoupled_stereo import plain
import numpy as np


def stored_map_entry_distance(pose, geometry, reference):
    if reference == 'internal_dock_pose':
        # Planar SLAM boat-centre distance to the fixed stopping point, not the wall.
        return math.dist(pose['position'][:2], geometry['internal_dock_pose'][:2])
    if reference == 'entrance_plane':
        return outside_distance(pose, geometry)  # Preserve older saved configurations.
    raise ValueError('Unknown stored-map handover distance reference')


class FreeDocking(previous.WaveDocking):
    # Optional handover defaults to inactive, including constructor-free replay/test objects.
    # Assignments in __init__ and at handover remain instance-local.
    stored_map_navigation = False

    def metric_geometry(self, rgb, depth, k, pose):
        if self.cfg.get('semantic_geometry_without_absolute_height', False):
            from semantic_geometry import metric_observation
            return metric_observation(rgb, depth, k, pose, self.pc)
        return super().metric_geometry(rgb, depth, k, pose)

    def __init__(self,*args):
        self.intent_pub=None
        self.stored_map_navigation = False
        super().__init__(*args)
        self.destroy_publisher(self.tp);self.destroy_publisher(self.sp)
        self.intent_pub=self.create_publisher(String,'/selene/free_motion/intent',1)
        self.stored_map_pub = self.create_publisher(Bool, '/selene/slam/stored_map_entry',
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.intent_sequence=0;self.last_intent_key=None;self.last_intent_wall=0.
        self.reference_routes={};self.recovery_by_epoch={};self.latest_drift={}
        self.latest_path_progress={}
        self.create_subscription(String,'/selene/free_motion/telemetry',self.drive_feedback,1)
        self.evidence.write('separate_free_motion_drive',actuator_publishers_removed=True,
                            pose_source='Stereo/IMU SLAM',ground_truth_input=False)

    def tick(self):
        with self.lock:
            limit = self.cfg.get('stored_map_entry_distance_m')
            saved = getattr(self, 'complete_docking_route', None)
            if (not self.stored_map_navigation and limit is not None and saved is not None
                    and self.pose is not None and self.phase in ('PRE_DOCK_ALIGNMENT',
                        'ENTRY_MAPPING', 'ENTRANCE_GEOMETRY_REFINEMENT',
                        'INTERNAL_ENTRY_PLANNING', 'INTERNAL_DOCKING')):
                reference = self.cfg.get('stored_map_entry_reference', 'entrance_plane')
                distance = stored_map_entry_distance(self.pose, saved['geometry'], reference)
                if math.isfinite(distance) and distance <= limit:
                    self.stored_map_navigation = True  # Never re-enable on wave drift outward.
                    self.geometry = copy.deepcopy(saved['geometry'])
                    self.retain_complete_route()
                    self.stored_map_pub.publish(Bool(data=True))
                    self.evidence.write('stored_map_entry_handover', stamp_s=self.now(),
                        distance_m=distance, distance_reference=reference, threshold_m=limit,
                        entrance_plane_distance_m=outside_distance(self.pose, saved['geometry']),
                        pose=copy.deepcopy(self.pose), berth_id=saved['berth_id'],
                        map_generation=self.local_map.generation,
                        path_generation=self.path_generation,
                        internal_goal=self.geometry['internal_dock_pose'],
                        pose_source='continuing stereo/IMU EKF with retained map correction',
                        semantic_input_paused=False, fresh_visual_corrections=True,
                        docking_map_updates_paused=True)
            if (self.stored_map_navigation and self.phase == 'ENTRY_MAPPING'
                    and self.now()-self.entry_start >= self.cfg['entry_mapping_hold_s']):
                # The complete route already contains accepted entry geometry and goal.
                # Do not wait for new semantic observations after deliberately pausing them.
                self.transition('ENTRANCE_GEOMETRY_REFINEMENT', self.now())
        return super().tick()

    def metric(self, msg):
        if not self.stored_map_navigation:
            return super().metric(msg)

    def graph_update(self, msg):
        with self.lock:
            if not self.stored_map_navigation:
                return super().graph_update(msg)

    def on_depth_snapshot(self, data):
        with self.lock:
            if not self.stored_map_navigation:
                return super().on_depth_snapshot(data)

    def drive_feedback(self,msg):
        value=json.loads(msg.data)
        self.last_requested_pwm=value['pwm']
        velocity=value['requested_velocity']
        self.command_speed_mps=velocity[0];self.command_yaw_rate=velocity[2]
        self.command_speed_estimate=value.get('measured_velocity',[0])[0]
        tr=value['tracking']
        if value.get('goal_epoch') == self.goal_epoch:
            self.latest_drift=tr
            self.latest_path_progress=dict(generation=value.get('path_generation'),
                                           index=value.get('path_index',0))
        self.metrics['max_cross_track_m']=max(self.metrics['max_cross_track_m'],tr.get('path_distance_m',0.))
        self.metrics['max_heading_error_deg']=max(self.metrics['max_heading_error_deg'],abs(tr.get('heading_error_deg',0.)))

    def intent(self,mode,**fields):
        if self.intent_pub is None:return
        key=(mode,self.phase,self.path_generation,self.goal_epoch)
        changed=key!=self.last_intent_key
        if not changed and time.monotonic()-self.last_intent_wall<.2:return
        if mode=='path':
            fields['recovery_active']=bool(self.path.get('recovery_active',False))
            if changed:
                fields['path']=self.path['path'].tolist()
                fields['reference_path']=self.reference_routes.get(self.goal_epoch,self.path['path']).tolist()
        self.intent_sequence+=1
        self.intent_pub.publish(String(data=json.dumps(dict(mode=mode,sequence=self.intent_sequence,
            phase=self.phase,path_generation=self.path_generation,goal_epoch=self.goal_epoch,
            stored_map_navigation=self.stored_map_navigation,**fields))))
        self.last_intent_key=key;self.last_intent_wall=time.monotonic()

    def publish(self,pwm):
        if any(v!=1500 for v in pwm):raise ValueError('Coordinator cannot publish powered PWM')
        self.last_requested_pwm=list(pwm)
        self.intent('neutral')

    def gps_car_like(self):
        if self.halted or self.done or self.start_stamp is None or self.now()-self.start_stamp<self.cfg.get('departure_settle_s',0):
            return self.publish([1500.]*4)
        if self.cfg.get('gps_end_at_selection_distance', False):
            # Latch the 7 m crossing on the control clock, not on delayed RGB.
            # Mapping remains active; a missing target/route cannot extend GPS guidance.
            self.goal_selection_ready({'source': self.now()})
            if getattr(self, 'goal_selection_opened_s', None) is not None:
                if not getattr(self, 'gps_handover_logged', False):
                    self.gps_handover_logged = True
                    self.evidence.write('gps_control_ended', stamp_s=self.now(),
                        crossing_stamp_s=self.goal_selection_opened_s,
                        selection_distance_m=self.cfg['goal_selection_distance_m'],
                        reason='selection_distance_reached',
                        next_pose_source='/localization/odometry')
                return self.publish([1500.]*4)
        self.intent('gps',goal=list(self.goal)[::-1],speed=self.ac['gps_cruise_speed_mps'])

    def goal_selection_ready(self, data):
        """Delay initial RGB selection only; mapping/GPS overlap keep running."""
        distance_limit = self.cfg.get('goal_selection_distance_m')
        if distance_limit is None or self.landmarks.locked_id:
            return True
        now = self.now()
        opened = getattr(self, 'goal_selection_opened_s', None)
        if opened is None:
            distance = (None if self.position is None else
                        math.dist(self.position, self.cfg['coarse_region_site_xy']))
            if distance is None or not math.isfinite(distance) or distance > distance_limit:
                if now - getattr(self, 'last_selection_wait_log_s', -math.inf) >= 1.:
                    self.last_selection_wait_log_s = now
                    self.evidence.write('goal_selection_wait', stamp_s=now,
                        gps_distance_m=distance, selection_distance_m=distance_limit,
                        reference_site_xy=self.cfg['coarse_region_site_xy'],
                        reason='waiting_for_GPS_approach_distance', mapping_continues=True)
                return False
            # Use ROS time, not the GPS header (which may use publication time).
            # Do not select from an older image captured before this crossing.
            self.goal_selection_opened_s = opened = now
            self.evidence.write('goal_selection_enabled', stamp_s=now,
                gps_distance_m=distance, selection_distance_m=distance_limit,
                reference_site_xy=self.cfg['coarse_region_site_xy'],
                not_before_image_source_s=opened)
        return data['source'] >= opened

    def schedule_association(self,data):
        with self.lock:
            if self.stored_map_navigation:
                return
            if not self.goal_selection_ready(data):
                return
        # Keep the locked map landmark; avoid expensive detector work every frame.
        period=self.cfg['wave_control']['free_motion']['locked_detection_period_s']
        if self.landmarks.locked_id and data['source']-getattr(self,'last_locked_detection',-math.inf)<period:return
        self.last_locked_detection=data['source']
        return super().schedule_association(data)

    def detection_job(self, job):
        if self.stored_map_navigation:
            return
        # The inherited landmark writer deep-copies the capture pose. A shallow
        # dict() leaves its nested interpolation audit as an uncopyable
        # MappingProxyType. Thaw only worker-local pose metadata; keep the
        # queued snapshot and its large image/depth/map arrays immutable.
        local_job = dict(job)
        local_job['pose'] = plain(job['pose'])
        return super().detection_job(local_job)

    def track(self,now):
        if self.phase not in ('PRE_DOCK_ALIGNMENT','INTERNAL_DOCKING') or self.path is None or self.pose is None:
            return self.publish([1500.]*4)
        metrics=goal_metrics(self.pose,self.goal_pose)
        self.metrics.update(final_position_error_m=metrics['position_error_m'],final_heading_error_deg=metrics['heading_error_deg'],final_speed_mps=metrics['speed_mps'])
        if self.phase=='PRE_DOCK_ALIGNMENT':
            target=self.landmarks.target()
            # Free-motion control can finish lateral/yaw alignment at the endpoint.
            # Merely crossing the outside plane must not skip that correction.
            if metrics['position_error_m']<=.25 and abs(metrics['heading_error_deg'])<=20.:
                self.predock_arrival=dict(stamp_s=now,pose=copy.deepcopy(self.pose),metrics=metrics,neutral_hold_s=0.,
                    transition_rule='pre-dock endpoint within 0.25m and heading within 20 degrees')
                self.evidence.write('predock_arrival',**self.predock_arrival)
                self.transition('ENTRY_MAPPING',now)
                return self.publish([1500.]*4)
        elif self.internal_goal_reached(metrics):
            self.publish([1500.]*4)
            self.final_hold.update(now,metrics,self.actual_pwm,aligned=True)
            if metrics['speed_mps']<.05:self.transition('GOAL_HOLD',now)
            return
        speed=self.cfg['internal_speed_mps'] if self.phase=='INTERNAL_DOCKING' else self.ac['cruise_speed_mps']
        target = self.landmarks.target()
        gap = target.get('coarse_gap') if target else None
        entrance = None if gap is None else {key: gap[key] for key in
            ('entrance_centre', 'inward_centreline')}
        self.intent('path',speed=speed,quay_entrance=entrance,
                    stop_pose=list(self.goal_pose) if self.phase=='INTERNAL_DOCKING' else None)

    def retain_complete_route(self):
        saved = getattr(self, 'complete_docking_route', None)
        if not self.cfg.get('single_docking_route', False) or saved is None:
            return False
        # Reuse the exact same read-only path through phase and gate changes.
        self.path = saved['plan']
        self.path_goal_epoch = self.goal_epoch
        self.reference_routes[self.goal_epoch] = self.path['path']
        self.recovery_by_epoch[self.goal_epoch] = False
        return True

    def transition(self, phase, now):
        super().transition(phase, now)
        # The inherited ENTRY_MAPPING transition retires its pre-dock-only
        # path. This profile already has the complete route, so restore it.
        with self.lock:
            self.retain_complete_route()

    def retain_entry_path(self, now):
        """Latch the accepted final route near the quay; caller owns self.lock."""
        if (not self.cfg.get('freeze_entry_path_near_quay', False) or
                self.phase != 'INTERNAL_DOCKING' or self.path is None or self.pose is None):
            return False
        frozen = getattr(self, 'frozen_entry_route', None)
        if frozen is not None:
            same_goal = np.allclose(frozen['goal'], self.goal_pose, atol=1e-6, rtol=0)
            if same_goal and frozen['berth_id'] == self.landmarks.locked_id:
                # Gate crossing changes the phase epoch, not the final endpoint.
                self.path_goal_epoch = self.goal_epoch
                self.reference_routes.setdefault(self.goal_epoch, self.path['path'])
                self.recovery_by_epoch[self.goal_epoch] = False
                return True
            self.frozen_entry_route = None
        if (self.path.get('recovery_active', False) or
                not np.allclose(self.path['path'][-1], self.goal_pose, atol=1e-6, rtol=0)):
            return False  # A temporary recovery route is not the complete entry path.
        target = self.landmarks.target()
        gap = target.get('coarse_gap') if target else None
        if gap is None:
            return False
        distance = outside_distance(self.pose, gap)
        if distance > self.cfg['wave_control']['free_motion']['near_quay_distance_m']:
            return False
        self.path = copy.deepcopy(self.path)
        self.path['path'].setflags(write=False)
        self.frozen_entry_route = dict(berth_id=self.landmarks.locked_id,
            goal=list(self.goal_pose), generation=self.path_generation)
        self.path_goal_epoch = self.goal_epoch
        self.recovery_by_epoch[self.goal_epoch] = False
        self.evidence.write('entry_path_frozen', stamp_s=now,
            entrance_plane_distance_m=distance, path=self.path['path'],
            **self.frozen_entry_route)
        return True

    def schedule_plan(self, now):
        with self.lock:
            if self.retain_complete_route() or self.retain_entry_path(now):
                return
        return super().schedule_plan(now)

    def skip_frozen_path_job(self, job):
        """Drop queued/in-flight replacements without changing route or PWM."""
        complete = self.retain_complete_route()
        if not complete and not self.retain_entry_path(self.now()):
            return False
        self.replan_completions += 1
        self.evidence.write('replan', phase=self.phase, request=job['request'],
            goal_epoch=job['epoch'], accepted=False, retained=True,
            reason='complete_docking_route_locked' if complete else 'entry_path_frozen',
            path_generation=self.path_generation)
        return True

    def planning_job(self,job):
        if job['kind']!='path':return super().planning_job(job)
        began=time.monotonic()
        with self.lock:
            if self.skip_frozen_path_job(job):
                return
            reference=self.reference_routes.get(job['epoch'])
            recovering=self.recovery_by_epoch.get(job['epoch'],False)
            cross_velocity=self.latest_drift.get('reference_cross_velocity_mps',0.) if job['epoch']==self.goal_epoch else 0.
            previous_plan = dict(self.path) if self.path is not None and self.path_goal_epoch == job['epoch'] else None
            previous_generation = self.path_generation
            progress = getattr(self, 'latest_path_progress', {})
            progress_index = progress.get('index', 0) if progress.get('generation') == previous_generation else 0
        decision_stamp=self.now()
        recovery_audit={};goal=job['goal']
        if reference is not None:
            recovering,rejoin,recovery_audit=recovery_decision(reference,job['start'],cross_velocity,recovering,
                self.cfg['wave_control']['free_motion']['drift'])
            if recovering:goal=rejoin
        validation = None
        geometry = route_audit = None
        complete_mode = self.cfg.get('single_docking_route', False)
        if complete_mode:
            plan, geometry, route_audit = plan_complete_route(job, self.pc, self.mc, self.cfg)
        if (not complete_mode and previous_plan is not None and
                previous_plan.get('recovery_active', False) == recovering and
                np.allclose(previous_plan['path'][-1], goal, atol=1e-6, rtol=0)):
            validation = validate_remaining_route(previous_plan, job['start'], job['snapshot'],
                self.pc, self.mc, job['planner_cfg'], progress_index)
        keep_current = validation is not None and validation['valid']
        if not complete_mode:
            plan = (previous_plan if keep_current else
                    free_plan(job['start'],goal,job['snapshot'],self.pc,self.mc,job['planner_cfg']))
        if plan is not None:
            plan.update(recovery_active=bool(recovering),recovery_goal=list(goal) if recovering else None)
        accepted=retained=False
        with self.lock:
            if self.skip_frozen_path_job(job):
                return
            self.replan_completions+=1
            if (plan is not None and job['request']>self.last_plan_committed and job['epoch']==self.goal_epoch
                    and job['target']['berth_id']==self.landmarks.locked_id and not self.done and self.phase!='GOAL_HOLD'
                    and (not keep_current or self.path_generation == previous_generation)):
                self.last_plan_committed=job['request']
                if keep_current:
                    self.path=dict(self.path, remaining_route_validation=validation)
                    retained=True
                else:
                    self.path_generation+=1;self.path=plan
                    self.path_goal_epoch=job['epoch'];self.path_index=self.segment_index=0;self.accepted_plans+=1
                    self.direction_sequences.append(plan['direction_sequence']);accepted=True
                    if complete_mode:
                        self.path = copy.deepcopy(plan)
                        self.path['path'].setflags(write=False)
                        self.geometry = copy.deepcopy(geometry)
                        self.landmarks.refine(self.geometry)
                        self.complete_docking_route = dict(plan=self.path,
                            geometry=copy.deepcopy(geometry), berth_id=self.landmarks.locked_id)
                        self.evidence.write('complete_docking_route_locked', stamp_s=self.now(),
                            path_generation=self.path_generation, berth_id=self.landmarks.locked_id,
                            path=self.path['path'], stage_poses=plan['stage_poses'],
                            geometry=self.geometry, diagnostics=route_audit)
                if job['epoch'] not in self.reference_routes:
                    frozen=plan['path'].copy();frozen.setflags(write=False)
                    self.reference_routes[job['epoch']]=frozen
                    self.evidence.write('reference_route_locked',goal_epoch=job['epoch'],path=frozen,goal=job['goal'])
                previous_recovery=self.recovery_by_epoch.get(job['epoch'],False)
                self.recovery_by_epoch[job['epoch']]=recovering
                if previous_recovery!=recovering:
                    self.evidence.write('path_recovery',active=bool(recovering),goal_epoch=job['epoch'],
                        stamp_s=self.now(),goal=goal,**recovery_audit)
        if reference is not None:
            self.evidence.write('recovery_evaluation',stamp_s=self.now(),decision_stamp_s=decision_stamp,
                phase=self.phase,request=job['request'],goal_epoch=job['epoch'],start_pose=list(job['start']),
                plan_accepted=accepted,decision_committed=accepted or retained,
                uncommitted_reason=None if accepted or retained else ('no_full_hull_route' if plan is None else 'superseded_or_finished'),
                **recovery_audit)
        self.evidence.write('replan',phase=self.phase,route_leg=job['leg'],request=job['request'],accepted=accepted,
            goal_epoch=job['epoch'],map_generation=job['snapshot']['generation'],plan=plan,duration_s=time.monotonic()-began,
            recovery=recovery_audit,retained=retained,remaining_route_validation=validation,
            complete_route_diagnostics=route_audit,
            reason='kept_valid_remaining_route' if retained else (None if plan else 'no_full_hull_free_motion_route'))
        if accepted:
            msg=RosPath();msg.header.frame_id='map';msg.header.stamp=self.get_clock().now().to_msg()
            for x,y,yaw in plan['path']:
                p=PoseStamped(header=msg.header);p.pose.position.x=float(x);p.pose.position.y=float(y)
                p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2);msg.poses.append(p)
            self.path_pub.publish(msg)

    def close(self):
        if self.start_stamp is None:self.start_stamp=self.now()
        super().close()


if __name__=='__main__':
    previous.WaveDocking=FreeDocking
    previous.main()
