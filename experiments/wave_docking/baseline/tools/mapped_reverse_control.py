"""Signed kinematic tracking and the mandatory neutral gear-change gate."""
import math

from mapped_curvature_control import pursuit


def signed_pursuit(path, pose, index, segment, lookahead, step, hard):
    start,end=segment['start_index'],segment['end_index']
    local=pursuit(path[start:end+1],pose,max(0,index-start),lookahead,step,hard)
    local['index']+=start
    x,y=local['lookahead_local']
    direction=segment['direction']
    # Do NOT negate 2*y/L^2 in reverse. Signed v supplies yaw-rate reversal.
    local['lookahead_heading_error_deg']=math.degrees(math.atan2(direction*y,direction*x))
    local['direction']=direction
    return local


def reverse_pwm(speed_command, signed_speed, curvature, yaw_rate, cfg, reverse_cfg, force_pwm):
    if speed_command>=0:
        return [1500.]*4
    demand=min(abs(speed_command),reverse_cfg['maximum_reverse_speed_mps'])
    magnitude=max(0.,min(cfg['maximum_force_per_thruster_n'],10*(demand-max(0.,-signed_speed))))
    surge=-magnitude
    differential=0.
    if -signed_speed>=.03 and magnitude>0:
        desired_rate=-min(demand,-signed_speed)*max(-.5,min(.5,curvature))
        torque_ned=-30*(desired_rate-yaw_rate)-105*desired_rate*abs(desired_rate)
        differential=max(-.6*magnitude,min(.6*magnitude,torque_ned/1.16))
    maximum=cfg['maximum_force_per_thruster_n']
    port=max(-maximum,min(0.,surge+differential))
    starboard=max(-maximum,min(0.,surge-differential))
    return [force_pwm(port)]*2+[force_pwm(starboard)]*2


class NeutralGearStop:
    def __init__(self,cfg):
        self.cfg=cfg
        self.start=None
        self.below_speed_since=None

    def begin(self,now,mono):
        self.start=(now,mono)
        self.below_speed_since=None

    def update(self,now,mono,speed,actual_pwm):
        if self.start is None:
            return dict(ready=False,timed_out=False,neutral_s=0.)
        valid=(speed<self.cfg['gear_stop_speed_mps'] and list(actual_pwm)==[1500.]*4)
        if not valid:
            self.below_speed_since=None
        elif self.below_speed_since is None:
            self.below_speed_since=(now,mono)
        held=min(now-self.below_speed_since[0],mono-self.below_speed_since[1]) if self.below_speed_since else 0.
        expired=max(now-self.start[0],mono-self.start[1])>=self.cfg['gear_stop_timeout_s']
        return dict(ready=valid and held>=self.cfg['gear_neutral_hold_s'] and not expired,
                    timed_out=expired,neutral_s=max(0.,held))
