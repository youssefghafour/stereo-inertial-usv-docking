#!/usr/bin/env python3
"""NEW integration guard: neutral PWM on timeout; no thrust model or steering mixer."""
import json
import math
import time
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Float64MultiArray, String
from sensor_msgs.msg import JointState


class Guard(Node):
    def __init__(self):
        super().__init__('vessel_command_guard')
        self.declare_parameter('source','manual')
        self.source=self.get_parameter('source').value
        if self.source not in ('manual','sitl'): raise ValueError('source must be manual or sitl')
        self.pwm=[1500.]*4
        self.angles=[3.1415]*4
        self.last=0.
        self.timed_out=True
        self.timeout_events=0
        self.active_timeout_events=0
        self.tp=self.create_publisher(Float64MultiArray,'/thruster_setpoints',10)
        self.sp=self.create_publisher(JointState,'/servo_setpoints',10)
        self.names=[f'selene/Joint{i}' for i in range(1,5)]
        self.create_subscription(Float64MultiArray,f'/selene/{self.source}/thruster_setpoints',self.thrust,10)
        self.create_subscription(JointState,f'/selene/{self.source}/servo_setpoints',self.servo,10)
        self.status_pub=self.create_publisher(String,'/selene/control/status',10)
        # Keep the existing wall-time watchdog alive even when /clock pauses.
        self.wall_clock=Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.2,self.status,clock=self.wall_clock)
        self.create_timer(.02,self.tick,clock=self.wall_clock)
    def thrust(self,msg):
        if len(msg.data)!=4 or any(not math.isfinite(v) or not 1100<=v<=1900 for v in msg.data):
            self.get_logger().error('Rejected thrust command: four PWM values in [1100,1900] required'); return
        self.pwm=list(msg.data); self.last=time.monotonic()
    def servo(self,msg):
        if len(msg.name)!=4 or set(msg.name)!=set(self.names) or len(msg.position)!=4: return
        if any(not math.isfinite(v) or not 0<=v<=2*math.pi for v in msg.position): return
        self.angles=[msg.position[msg.name.index(n)] for n in self.names]
    def status(self):
        self.status_pub.publish(String(data=json.dumps({'wall':time.monotonic(),'source':self.source,
            'command_age':time.monotonic()-self.last if self.last else None,'timed_out':self.timed_out,
            'timeout_events':self.timeout_events,'active_timeout_events':self.active_timeout_events})))
    def tick(self):
        # The upstream curve maps literal zero to REVERSE thrust. Neutral is 1500.
        expired=time.monotonic()-self.last>=.5
        if expired and not self.timed_out:
            self.timeout_events+=1
            active=any(v<1480 or v>1520 for v in self.pwm)
            self.active_timeout_events+=int(active)
            self.get_logger().warning(f'Command timeout -> PWM 1500; active={active}; age={time.monotonic()-self.last:.3f}s')
        self.timed_out=expired
        self.tp.publish(Float64MultiArray(data=self.pwm if not expired else [1500.]*4))
        msg=JointState(name=self.names,position=self.angles); msg.header.stamp=self.get_clock().now().to_msg(); self.sp.publish(msg)


def main():
    # Keep the ROS context alive long enough to publish shutdown neutral.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO); n=Guard()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass
    finally:
        if rclpy.ok():
            n.pwm=[1500.]*4; n.last=0.; n.tick()
        n.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__=='__main__': main()
