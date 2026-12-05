"""Detected posts -> capture-time SLAM positions -> persistent adjacent pair.

No site geometry, GPS pose or simulator pose is used here. RGB chooses posts;
metric geometry comes from supported stereo/neural depth and the observed map.
"""
import copy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from full_mock_docking_geometry import (
    CAMERA, VisualLandmark, coherence, box_iou, occupied_points, seeded_refinement,
)
from berth_path_demo import select_detection


class PostDetector:
    """Small RF-DETR adapter for the existing detection-job/annotation interface."""
    names = {0: 'unused_class_0', 1: 'post'}
    task = 'detect'

    def __init__(self, weights):
        import torch
        from rfdetr import RFDETRLarge
        state = torch.load(weights, map_location='cpu', weights_only=True)['model']
        expected = {'class_embed.weight': (2, 256),
            'backbone.0.encoder.encoder.embeddings.position_embeddings': (1, 1937, 384),
            'backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight': (384, 3, 16, 16)}
        for key, shape in expected.items():
            if tuple(state[key].shape) != shape:
                raise ValueError('Checkpoint architecture differs from verified RF-DETR Large: '+key)
        self.detector = RFDETRLarge(pretrain_weights=weights, device='cpu', num_classes=1)
        loaded = self.detector.model.model.state_dict()
        if any(k not in loaded or not torch.equal(v, loaded[k]) for k,v in state.items()):
            raise ValueError('Not every supplied weight was loaded unchanged')

    def predict(self, source, conf=.25, **_):
        import cv2
        import torch
        from ultralytics.engine.results import Results
        detections = self.detector.predict(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), threshold=conf)
        keep = detections.class_id == 1
        boxes = np.column_stack((detections.xyxy[keep], detections.confidence[keep], detections.class_id[keep]))
        # Existing detection jobs use Boxes.xyxy.cpu(); match the native YOLO
        # tensor interface even though RF-DETR emits NumPy arrays.
        return [Results(source, path='', names=self.names,
                        boxes=torch.from_numpy(boxes.astype(np.float32)))]


def post_observation(detection, job, pc):
    """Use supported pixels on the physical face, never empty box-centre depth."""
    depth, k = job['depth'], np.asarray(job['k'])
    h,w = depth.shape
    x0,y0,x1,y1 = detection['xyxy']
    x0,x1 = max(0,int(x0)),min(w,math.ceil(x1))
    y0,y1 = max(0,int(y0)),min(h,math.ceil(y1))
    mask = np.zeros(depth.shape,bool);mask[y0:y1,x0:x1] = True
    mask &= job['good'] & np.isfinite(depth) & (depth>=pc['minimum_depth_m']) & (depth<=pc['maximum_depth_m'])
    v,u = np.nonzero(mask);z=depth[v,u]
    if not len(z):return None,'post_depth_unavailable'
    median=np.median(z);mad=np.median(abs(z-median))
    keep=abs(z-median)<=max(.15,3*1.4826*mad);v,u,z=v[keep],u[keep],z[keep]
    percent=100*len(z)/max(1,(x1-x0)*(y1-y0))
    if len(z)<pc['minimum_boundary_pixels'] or percent<pc['minimum_valid_depth_percentage']:
        return None,'insufficient_post_support'
    body=np.column_stack((CAMERA[0]+z,CAMERA[1]-(u-k[0,2])*z/k[0,0],CAMERA[2]-(v-k[1,2])*z/k[1,1]))
    rot=Rotation.from_quat(job['pose']['quaternion']).as_matrix()
    world=body@rot.T+job['pose']['position']
    position=np.median(world,axis=0)
    return dict(position=position.tolist(),confidence=detection['confidence'],detection=copy.deepcopy(detection),
        pixels=len(z),valid_percent=percent,optical_z_m=float(np.median(z)),mad_m=float(mad),
        capture_stamp=job['rgb_stamp'],source='metric_ROI_points_and_capture_time_SLAM_pose'),None


def pair_geometry(posts, camera, cfg, source, generation, berth_id='post_pair_001'):
    points=np.array([p['position'][:2] for p in posts]);centre=points.mean(axis=0)
    lateral=points[1]-points[0];width=float(np.linalg.norm(lateral))
    if not cfg['minimum_gap_width_m']<=width<=cfg['maximum_gap_width_m']:
        return None
    lateral/=width;inward=np.array([-lateral[1],lateral[0]])
    if inward@(centre-np.asarray(camera)[:2])<0:inward=-inward
    outward=-inward;heading=float(math.atan2(inward[1],inward[0]))
    # Plot/entry-refinement seeds are post faces, not invented two-metre walls.
    boundaries=[]
    for p in posts:
        boundaries.append(dict(centre=p['position'][:2],tip=p['position'][:2],outward=outward.tolist(),
            normal=[-outward[1],outward[0]],length_m=0.,support=dict(occupied_support_cells=p['pixels'],
            residual_m=p['mad_m']),source='detected_post_face'))
    return dict(berth_id=berth_id,entrance_centre=centre.tolist(),entrance_width_m=width,
        left_entrance_boundary=points[0].tolist(),right_entrance_boundary=points[1].tolist(),boundaries=boundaries,
        inward_heading_rad=heading,inward_centreline=inward.tolist(),
        predock_pose=[*(centre-cfg['predock_standoff_m']*inward),heading],map_generation=generation,
        source_stamp=source,posts=copy.deepcopy(posts),midpoint_definition='mean of the two supported post map positions')


class PostPairLandmarks(VisualLandmark):
    """Lock adjacent physical posts once; no target-loss timeout or reselection."""
    def observe(self, detections, job, now):
        reason,info=coherence(job,self.last_source,now)
        if reason:return dict(discard_reason=reason,**info)
        self.last_source=job['rgb_stamp']
        ordered=sorted((d for d in detections if d['confidence']>=self.pc['confidence_threshold']),
                       key=lambda d:(d['xyxy'][0]+d['xyxy'][2])/2)
        if self.locked_id:
            target=self.items[self.locked_id]
            # Re-observation is diagnostic only; stored map positions survive box drift/loss.
            from incremental_mock_mapping import project_point
            visible=[];matches=0
            for post in target['posts']:
                pixel=project_point(post['position'][:2],job['pose'],job['k'],CAMERA,height=post['position'][2])
                inside=pixel is not None and 0<=pixel[0]<640 and 0<=pixel[1]<480;visible.append(inside)
                if inside:
                    matches+=any(d['xyxy'][0]-8<=pixel[0]<=d['xyxy'][2]+8 and
                        d['xyxy'][1]-8<=pixel[1]<=d['xyxy'][3]+8 for d in ordered)
            if matches:target['last_observation_stamp']=job['rgb_stamp'];target['observation_count']+=1
            return dict(discard_reason=None,newly_locked=False,matched=matches>0,in_image=any(visible),
                visible_posts=sum(visible),matched_posts=matches,stored_target_available=True,
                map_geometry_changed=False,selected_id=self.locked_id,**info)
        observations=[];rejected=[]
        for d in ordered:
            post,why=post_observation(d,job,self.pc);observations.append(post)
            if why:rejected.append(dict(index=d['index'],reason=why))
        candidates=[]
        for i in range(len(ordered)-1):
            # Never bridge over an intervening detection with unsupported depth.
            a,b=observations[i:i+2]
            if a is None or b is None:continue
            gap=pair_geometry([a,b],job['camera'],self.cfg,job['rgb_stamp'],job['map_generation'])
            if gap:
                candidates.append(dict(confidence=min(a['confidence'],b['confidence']),gap=gap,indices=[i,i+1]))
        selected,tied=select_detection(candidates,self.pc['tie_tolerance'],self.pc['random_seed'])
        if selected is None:return dict(discard_reason='no_adjacent_supported_post_pair',rejected=rejected,**info)
        choice=candidates[selected];gap=choice['gap'];posts=gap['posts'];boxes=[p['detection']['xyxy'] for p in posts]
        box=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
        centre3=np.mean([p['position'] for p in posts],axis=0).tolist();self.locked_id=gap['berth_id']
        self.items[self.locked_id]=dict(berth_id=self.locked_id,position=centre3,coarse_position=centre3,
            entrance_centre=gap['entrance_centre'],coarse_gap=gap,posts=posts,predock_pose=gap['predock_pose'],
            heading=gap['inward_heading_rad'],confidence=choice['confidence'],
            selected_detection=dict(index=selected,class_name='adjacent_post_pair',confidence=choice['confidence'],xyxy=box),
            raw_box=box,first_observation_stamp=job['rgb_stamp'],last_observation_stamp=job['rgb_stamp'],
            observation_count=1,locked=True,geometry_refined=False,tie_seed=self.pc['random_seed'] if len(tied)>1 else None,
            capture_pose=copy.deepcopy(dict(job['pose'])),capture_stamp_s=job['rgb_stamp'],calibration_k=np.asarray(job['k']).tolist(),
            semantics='entrance midpoint between two adjacent stereo-supported detected posts')
        return dict(discard_reason=None,newly_locked=True,matched=True,in_image=True,
            selected_id=self.locked_id,candidate_pairs=len(candidates),rejected_posts=rejected,
            post_map_positions=[p['position'] for p in posts],**info)


def refine_post_pair(snapshot, entry, target, cfg, mc):
    """Refine lateral side lines near stored posts; retain invisible post seeds.

    The midpoint is never selected from a berth-sized RGB box. A rear wall must
    actually be observed to define the requested 0.20 m bow gap.
    """
    from full_mock_docking_geometry import boundary_fit
    saved=copy.deepcopy(target);gap=saved['coarse_gap'];points=occupied_points(snapshot)
    outward=-np.asarray(gap['inward_centreline']);side=np.array([-outward[1],outward[0]])
    diagnostics=[]
    # Sort in increasing projection onto outward-left, as required by boundary_fit.
    boundaries=sorted(gap['boundaries'],key=lambda b:np.dot(b['tip'],side))
    for i,b in enumerate(boundaries):
        rel=points-np.asarray(b['tip']);longitudinal=rel@(-outward)
        nearby=points[(abs(rel@side)<=cfg['gap_boundary_update_distance_m'])&(longitudinal>=-.15)&(longitudinal<=3.)]
        updated,record=boundary_fit(nearby,outward,1 if i==0 else -1,snapshot['meta']['resolution'],cfg)
        if updated is not None:
            axis=np.array(updated['outward']);c=np.array(updated['centre'])
            updated['tip']=(c+axis*(np.dot(b['tip'],outward)-c@outward)/(axis@outward)).tolist()
            boundaries[i]=updated
        else:
            # No complete side line is required: retain the measured post as seed.
            b['length_m']=0.
        record['retained_post_seed']=updated is None;diagnostics.append(record)
    gap['boundaries']=boundaries
    # Reuse the existing rear-wall support and staged-goal calculation.
    geometry,reason,detail=seeded_refinement(snapshot,entry,saved,cfg,mc)
    diagnostics.extend(detail)
    if geometry is None:return None,reason,diagnostics
    if not geometry['rear_boundary_visible']:
        return None,'rear_wall_not_yet_observed_for_0.20m_goal',diagnostics
    # The post midpoint/normal defines this entrance permanently. Side-wall
    # fits can refine obstacle support, but must not shift the selected gap.
    entrance=np.asarray(target['coarse_gap']['entrance_centre'])
    entrance_axis=np.asarray(target['coarse_gap']['inward_centreline'])
    entrance_heading=target['coarse_gap']['inward_heading_rad']
    # The internal corridor may taper or differ from the post-face normals.
    # Refine its final goal between observed side walls, without moving the
    # locked entrance midpoint or the mandatory gate-crossing waypoint.
    centre=np.asarray(geometry['entrance_centre'])
    inward=np.asarray(geometry['inward_centreline'])
    heading=geometry['inward_heading_rad']
    fitted_wall=centre+geometry['rear_boundary_depth_m']*inward
    expected=float((fitted_wall-centre)@inward)
    relative=points-centre;longitudinal=relative@inward
    lateral=relative@np.array([-inward[1],inward[0]])
    # A median wall plane can lie behind its nearer observed cells. The requested
    # bow gap is measured to the nearest observed face in the bow corridor,
    # within the already supported rear-wall fit; no obstacle cell is removed.
    resolution=snapshot['meta']['resolution']
    corridor=(abs(lateral)<=mc.get('hull_half_width_m',.445126)+resolution/2)
    wall=corridor&(abs(longitudinal-expected)<=cfg['line_inlier_distance_m'])
    if not wall.any():return None,'rear_wall_not_observed_across_bow',diagnostics
    rear=float(longitudinal[wall].min())-resolution/2
    depth=rear-mc['hull_half_length_m']-cfg['desired_final_bow_gap_m']
    if depth<=cfg['gate_crossing_depth_m']:
        return None,'observed_slot_too_shallow',diagnostics
    geometry.update(entrance_centre=entrance.tolist(),inward_centreline=entrance_axis.tolist(),
        inward_heading_rad=entrance_heading,locked_midpoint_preserved=True,
        internal_corridor_centre=centre.tolist(),internal_corridor_heading_rad=heading,
        rear_wall_normal=inward.tolist(),
        gate_crossing_pose=[*(entrance+cfg['gate_crossing_depth_m']*entrance_axis),entrance_heading],
        rear_boundary_depth_m=rear,internal_entry_depth_m=depth,
        internal_dock_pose=[*(centre+depth*inward),heading],
        desired_bow_gap_m=cfg['desired_final_bow_gap_m'],posts=copy.deepcopy(target['posts']),
        rear_wall_point=(centre+rear*inward).tolist(),rear_wall_support_cells=int(wall.sum()),
        rear_wall_definition='nearest occupied cell face in the supported rear-wall bow corridor',
        internal_goal_method='observed_wall_minus_hull_half_length_minus_0.20m')
    if cfg.get('gate_at_post_midpoint',False):
        # Cross the actual detected entrance, then steer toward the inner goal.
        # Keeping the waypoint 0.25 m inside would force a straight segment
        # beyond the posts before allowing the necessary corridor alignment.
        delta=np.asarray(geometry['internal_dock_pose'][:2])-entrance
        geometry['gate_crossing_pose']=[*entrance,math.atan2(delta[1],delta[0])]
    return geometry,None,diagnostics


def bow_to_wall(pose, geometry, half_length):
    inward=np.asarray(geometry.get('rear_wall_normal',geometry['inward_centreline']));wall=np.asarray(geometry['rear_wall_point'])
    bow=np.asarray(pose['position'][:2])+half_length*np.array([math.cos(pose['yaw']),math.sin(pose['yaw'])])
    return float((wall-bow)@inward)
