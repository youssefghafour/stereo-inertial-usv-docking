"""Opt-in continuous entry: user speed profile and existing full thrust curve."""
import math
import xml.etree.ElementTree as ET
import numpy as np


def entry_speed(outside_distance_m, cruise=1., internal=.3):
    """Distance-based ramp; callers supply the selected experiment's speeds."""
    if not math.isfinite(outside_distance_m):raise ValueError('Non-finite dock distance')
    return internal+(cruise-internal)*min(1.,max(0.,outside_distance_m-1.))


def progress_speed(distance, direction, cfg, ac, rc, gps=False):
    """Restored slow settings without reintroducing the near-waypoint stall."""
    if cfg.get('progress_speed_profile') != 'low_speed':
        return direction*entry_speed(distance), None
    if gps:
        return ac['gps_cruise_speed_mps'], ac['gps_maximum_force_per_thruster_n']
    forward=entry_speed(distance,ac['cruise_speed_mps'],cfg['internal_speed_mps'])
    speed=forward if direction>0 else -min(forward,rc['maximum_reverse_speed_mps'])
    return speed,ac['maximum_force_per_thruster_n']


def path_replanning_phase(phase, continuous):
    # Refinement owns the single planning slot until its geometry is available.
    # A same-tick path request must not replace that indispensable geometry job.
    return phase in ('COARSE_PRE_DOCK_PLANNING','PRE_DOCK_ALIGNMENT',
                     'INTERNAL_ENTRY_PLANNING','INTERNAL_DOCKING') or (continuous and phase=='ENTRY_MAPPING')


def outside_distance(pose, gap):
    return float((np.asarray(gap['entrance_centre'])-pose['position'][:2])@
                 np.asarray(gap['inward_centreline']))


def wall_gap(pose, geometry, half_length, half_width):
    normal=np.asarray(geometry.get('rear_wall_normal',geometry['inward_centreline']))
    forward=np.array([math.cos(pose['yaw']),math.sin(pose['yaw'])])
    side=np.array([-forward[1],forward[0]])
    extent=half_length*abs(forward@normal)+half_width*abs(side@normal)
    return float((np.asarray(geometry['rear_wall_point'])-pose['position'][:2])@normal-extent)


def crossed_segment_end(pose, path, segment, tolerance):
    """A cusp is passed by distance OR its incoming tangent plane."""
    end=np.asarray(path[segment['end_index']]);delta=np.asarray(pose[:2])-end[:2]
    tangent=segment['direction']*np.array([math.cos(end[2]),math.sin(end[2])])
    return np.linalg.norm(delta)<=tolerance or float(delta@tangent)>=0.


def plan_inside_standoff(start,geometry,snapshot,pc,mc,cfg):
    """Finish inside the locked slot at the wall gap, without an exact yaw gate.

    Reuses the existing car-like arc sampler and full-hull collision checker.
    The nominal internal pose remains in the report; user acceptance is entry
    and wall stand-off, not an exact terminal pose or a return to the gate.
    """
    from mapped_reverse_planner import primitive,assemble,segment_stats
    from incremental_mock_mapping import LocalCollision
    pose=dict(position=np.asarray(start[:2]),yaw=start[2])
    if outside_distance(pose,geometry)>0:return None
    collision=LocalCollision(snapshot,pc,mc);candidates=[]
    target=cfg['desired_final_bow_gap_m'];radius=cfg['planner_curvature_per_m']
    gap=wall_gap(pose,geometry,mc['hull_half_length_m'],pc['hull_half_width_m'])
    if gap<=target:return None
    for curvature in (0.,-radius/2,radius/2,-radius,radius):
        path=primitive(start,1,curvature,max(1.,2*gap),pc['path_step_m'])
        distances=np.array([wall_gap(dict(position=p[:2],yaw=p[2]),geometry,
            mc['hull_half_length_m'],pc['hull_half_width_m']) for p in path])
        reached=np.flatnonzero(distances<=target)
        if not len(reached):continue
        path=path[:reached[0]+1]
        clearance=collision.clearance(path)
        overlap=clearance+cfg['numerical_epsilon_m']<cfg['forward_clearance_m']
        if overlap and not cfg.get('allow_simulated_route_overlap',False):continue
        plan=assemble([(1,path,'internal_wall_standoff')],'inside_arc')
        length,curve,_=segment_stats(path)
        unknown=collision.unknown_fraction(path)
        normal=np.asarray(geometry['inward_centreline']);side=np.array([-normal[1],normal[0]])
        lateral=abs(float((path[-1,:2]-geometry['entrance_centre'])@side))
        heading=abs(math.atan2(math.sin(path[-1,2]-geometry['inward_heading_rad']),
                               math.cos(path[-1,2]-geometry['inward_heading_rad'])))
        plan.update(length_m=length,curvature_per_m=curve,clearance_m=clearance,
            reverse_distance_m=0.,unknown_hull_fraction=unknown,
            cost=length+2*unknown+2*lateral+heading+100*max(0.,-clearance),
            map_generation=snapshot['generation'],terminal_pose=path[-1].tolist(),
            simulated_map_overlap=bool(overlap),collision_free=not overlap)
        candidates.append(plan)
    return min(candidates,key=lambda p:p['cost']) if candidates else None


class ProfiledSurge:
    """Speed PI plus recorded drag feed-forward; existing yaw mixer convention.

    All four calibrated axes retain the same surge direction. No lateral or
    zero-speed rotational command. No safety state or acceptance gate lives here.
    """
    def __init__(self, robot_file, cfg):
        robot=ET.parse(robot_file).getroot().find('robot')
        curves=[]
        for actuator in robot.findall("actuator[@type='thruster']"):
            model=actuator.find('thrust_model')
            curves.append((list(map(float,model.find('input').get('value').split())),
                           list(map(float,model.find('output').get('value').split()))))
        if len(curves)!=4 or any(c!=curves[0] for c in curves):raise ValueError('Thruster calibration differs')
        self.pwm,self.force=map(np.asarray,curves[0])
        self.drag=cfg['surge_drag_feedforward_n_per_mps2']
        self.kp=cfg.get('surge_speed_kp_n_per_mps',20.)
        self.ki=cfg.get('surge_speed_ki_n_per_m',8.)
        self.integral=0.;self.last=None;self.direction=0

    def inverse(self, force):
        if not math.isfinite(force):raise ValueError('Non-finite force')
        if abs(force)<.03:return 1500.
        if force>0:return float(np.interp(force,self.force[3:],self.pwm[3:]))
        return float(np.interp(force,self.force[:3],self.pwm[:3]))

    def step(self, demand, speed, curvature, yaw_rate, now, force_limit=None):
        if not all(math.isfinite(x) for x in [demand,speed,curvature,yaw_rate,now]):
            raise ValueError('Non-finite propulsion input')
        if abs(demand)<=.001:
            self.integral=0.;self.last=now
            return [1500.]*4,0.,0.
        sign=1 if demand>0 else -1
        if sign!=self.direction:self.integral=0.;self.direction=sign
        dt=0. if self.last is None else max(0.,now-self.last);self.last=now
        maximum=float(self.force[-1] if sign>0 else -self.force[0])
        if force_limit is not None:
            if not math.isfinite(force_limit) or force_limit<=0:raise ValueError('Invalid force limit')
            maximum=min(maximum,force_limit)
        target=abs(demand);error=target-sign*speed
        feed=self.drag*target*target
        raw=feed+self.kp*error+self.integral
        if (0<raw<maximum) or (raw>=maximum and error<0) or (raw<=0 and error>0):
            self.integral=float(np.clip(self.integral+self.ki*error*dt,-maximum,maximum))
        magnitude=float(np.clip(feed+self.kp*error+self.integral,0,maximum))
        curvature=float(np.clip(curvature,-.5,.5));rate=differential=0.
        if sign*speed>=.03 and magnitude>0:
            rate=sign*min(target,abs(speed))*curvature
            torque_ned=-30*(rate-yaw_rate)-105*rate*abs(rate)
            differential=float(np.clip(torque_ned/1.16,-magnitude,magnitude))
        force=sign*magnitude
        port=float(np.clip(force+differential,0,maximum) if sign>0 else np.clip(force+differential,-maximum,0))
        star=float(np.clip(force-differential,0,maximum) if sign>0 else np.clip(force-differential,-maximum,0))
        return [self.inverse(port)]*2+[self.inverse(star)]*2,demand,rate
