#!/usr/bin/env python3
"""Manual PWM/azimuth command publisher for the integrated Selene.

Publishes the upstream actuator units: four ESC PWM values [1100,1900]
and four azimuth servo pulse-equivalents converted to Stonefish radians [0,2pi].
The launch guard converts inactivity to neutral ESC 1500 and holds steering.
"""
import argparse
import math
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--throttle', type=float, default=1500, help='all four PWM values')
    p.add_argument('--left', type=float, help='override port/left pair PWM')
    p.add_argument('--right', type=float, help='override starboard/right pair PWM')
    p.add_argument('--azimuth-deg', type=float, default=180, help='all four azimuth angles')
    p.add_argument('--seconds', type=float, default=5)
    a = p.parse_args()
    vals = [a.throttle] * 4
    if a.left is not None: vals[0] = vals[1] = a.left
    if a.right is not None: vals[2] = vals[3] = a.right
    if any(not 1100 <= x <= 1900 for x in vals): p.error('PWM values must be 1100..1900')
    angle = math.radians(a.azimuth_deg)
    if not 0 <= angle <= 2*math.pi: p.error('azimuth must be 0..360 degrees')
    rclpy.init(); n = Node('vessel_manual_control')
    tp = n.create_publisher(Float64MultiArray, '/selene/manual/thruster_setpoints', 10)
    sp = n.create_publisher(JointState, '/selene/manual/servo_setpoints', 10)
    names = [f'selene/Joint{i}' for i in range(1, 5)]
    end = time.monotonic() + a.seconds
    try:
        while time.monotonic() < end:
            tp.publish(Float64MultiArray(data=vals))
            msg = JointState(name=names, position=[angle]*4)
            msg.header.stamp = n.get_clock().now().to_msg(); sp.publish(msg)
            rclpy.spin_once(n, timeout_sec=.02)
    finally:
        tp.publish(Float64MultiArray(data=[1500]*4)); n.destroy_node(); rclpy.shutdown()


if __name__ == '__main__': main()
