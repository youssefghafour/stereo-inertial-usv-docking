#!/usr/bin/env python3
"""Timestamped IMU horizon mask for the existing rectified stereo pipeline.

Does not warp, reproject, resize or relabel images. Both original pinhole
calibrations and source stamps remain unchanged. No simulator pose/GPS/truth
input. A frozen IMU yaw datum also aligns visual odometry before EKF fusion.
"""
from collections import deque
import copy
import json

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from scipy.spatial.transform import Rotation, Slerp
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import String
from rtabmap_msgs.msg import RGBDImage
from tf2_ros import Buffer, TransformException, TransformListener
from vessel_slam_localisation import corrected_pose


def stamp_ns(stamp):
    return stamp.sec * 1000000000 + stamp.nanosec


class AttitudeHistory:
    def __init__(self, capacity=500):
        self.samples = deque(maxlen=capacity)

    def add(self, stamp, quaternion):
        q = np.asarray(quaternion, dtype=float)
        if not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .01:
            return False
        if self.samples and stamp < self.samples[-1][0]:
            return False
        if self.samples and stamp == self.samples[-1][0]:
            self.samples.pop()
        self.samples.append((stamp, q))
        return True

    def at(self, stamp, max_gap_ns=30000000):
        """Interpolate only a measured bracket; never extrapolate stale attitude."""
        if len(self.samples) < 2:
            return None
        times = np.array([v[0] for v in self.samples], dtype=np.int64)
        if stamp < times[0] or stamp > times[-1]:
            return None
        i = min(max(1, int(np.searchsorted(times, stamp))), len(times)-1)
        lo, hi = self.samples[i-1], self.samples[i]
        if hi[0]-lo[0] > max_gap_ns:
            return None
        rotation = Slerp([0, (hi[0]-lo[0])*1e-9], Rotation.from_quat([lo[1],hi[1]]))(
            [(stamp-lo[0])*1e-9])[0]
        return rotation, (lo[0], hi[0])


def horizon_weights(width, height, k, up_optical, feather_fraction=.02):
    """Keep world-up rays; feather ABOVE the horizon to avoid a synthetic edge."""
    up = np.asarray(up_optical, dtype=float)
    k = np.asarray(k, dtype=float).reshape(3,3)
    if not np.isfinite(up).all() or not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0:
        raise ValueError('Invalid gravity or camera calibration')
    x = (np.arange(width, dtype=np.float32)-k[0,2])/k[0,0]
    y = (np.arange(height, dtype=np.float32)-k[1,2])/k[1,1]
    vertical = up[0]*x[None,:] + up[1]*y[:,None] + up[2]
    # Approximate two-percent image-height feather equals the old calm-water
    # exclusion margin. No below-horizon water pixels are admitted.
    band = max(1e-6, feather_fraction*height/k[1,1])
    t = np.clip(vertical/band, 0, 1)
    return (t*t*(3-2*t)).astype(np.float32)


def mask_image(message, weights):
    channels = {'rgb8':3, 'bgr8':3, 'mono8':1}.get(message.encoding)
    if channels is None or weights.shape != (message.height,message.width):
        raise ValueError('Unsupported stereo encoding or mask dimensions')
    raw = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height,message.step)
    pixels = raw[:,:message.width*channels].reshape(message.height,message.width,channels)
    data = raw.copy()
    data[:,:message.width*channels] = np.rint(pixels*weights[:,:,None]).astype(np.uint8).reshape(message.height,-1)
    result = copy.copy(message)
    result.data = data.tobytes()
    return result


def rotation(transform):
    q = transform.transform.rotation
    return Rotation.from_quat([q.x,q.y,q.z,q.w])


def visual_frame_alignment(message, odom_attitude):
    """One yaw datum, from IMU-derived TF; preserve gravity and visual scale."""
    q = message.pose.pose.orientation
    visual = Rotation.from_quat([q.x,q.y,q.z,q.w])
    offset = odom_attitude.as_euler('xyz')[2] - visual.as_euler('xyz')[2]
    tr = TransformStamped()
    tr.header.frame_id = 'odom'
    q = Rotation.from_euler('z',offset).as_quat()
    tr.transform.rotation.x, tr.transform.rotation.y = map(float,q[:2])
    tr.transform.rotation.z, tr.transform.rotation.w = map(float,q[2:])
    return tr


class ImuStereo(Node):
    def __init__(self, name='vessel_slam_imu_stereo', align_visual=True,
                 stereo_topic='/selene/slam/imu_stereo'):
        super().__init__(name)
        self.history = AttitudeHistory()
        self.imu_frame = None
        self.pending = None
        self.last_source = -1
        self.replaced = 0
        self.visual_pending = None
        self.visual_alignment = None
        self.visual_last = -1
        self.publish_horizon_stereo = self.declare_parameter('publish_horizon_stereo', True).value
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(RGBDImage, stereo_topic, 2)
        self.audit = self.create_publisher(String, '/selene/slam/imu_stereo_diagnostics', 20)
        self.visual_publisher = (self.create_publisher(Odometry, '/selene/slam/visual_odom_local', 20)
                                 if align_visual else None)
        self.create_subscription(Imu, '/selene/slam/imu', self.imu, 200)
        if self.publish_horizon_stereo:
            self.create_subscription(RGBDImage, '/selene/slam/rgbd_image', self.receive, 2)
        if align_visual:
            self.create_subscription(Odometry, '/selene/slam/visual_odom', self.visual, 20)
        self.create_timer(.01, self.process)

    def imu(self, message):
        q = message.orientation
        if self.history.add(stamp_ns(message.header.stamp), [q.x,q.y,q.z,q.w]):
            self.imu_frame = message.header.frame_id

    def receive(self, message):
        if self.pending is not None:
            self.replaced += 1
        self.pending = message

    def visual(self, message):
        q = message.pose.pose.orientation
        # RTAB-Map's lost output is zero quaternion / 9999 covariance, not a
        # position measurement. Leave the existing EKF predicting from IMU.
        values = [q.x,q.y,q.z,q.w,message.pose.pose.position.x,
                  message.pose.pose.position.y,message.pose.pose.position.z]
        if not np.isfinite(values).all() or np.linalg.norm(values[:4]) < .9 or max(message.pose.covariance) >= 9999:
            return
        if message.header.frame_id != 'odom' or message.child_frame_id != 'selene/base_link':
            self.get_logger().error('Unexpected visual-odometry frames')
            return
        self.visual_pending = message
        self.publish_visual()

    def publish_visual(self):
        if self.visual_publisher is None:
            return
        message = self.visual_pending
        if message is None or stamp_ns(message.header.stamp) <= self.visual_last:
            return
        if self.visual_alignment is None:
            try:
                tf = self.buffer.lookup_transform('odom', message.child_frame_id,
                                                  Time.from_msg(message.header.stamp))
            except TransformException:
                return
            # Until this first visual measurement, EKF orientation is IMU-only.
            # Freeze the datum: never use subsequent EKF poses to correct VO.
            self.visual_alignment = visual_frame_alignment(message,rotation(tf))
            q = self.visual_alignment.transform.rotation
            yaw = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_euler('xyz')[2]
            self.get_logger().info(f'Frozen visual->IMU odom yaw datum: {np.degrees(yaw):.6f} deg; '
                                   f'source_ns={stamp_ns(message.header.stamp)}; no translation/scale fit')
        self.visual_publisher.publish(corrected_pose(message,self.visual_alignment))
        self.visual_last = stamp_ns(message.header.stamp)
        self.visual_pending = None

    def process(self):
        self.publish_visual()
        if not self.publish_horizon_stereo:
            return
        message = self.pending
        if message is None or self.imu_frame is None:
            return
        stamp = stamp_ns(message.rgb.header.stamp)
        if stamp <= self.last_source:
            self.pending = None
            return
        if stamp != stamp_ns(message.depth.header.stamp):
            self.get_logger().error('Unequal stereo stamps; pair not used')
            self.pending = None
            return
        bracket = self.history.at(stamp)
        if bracket is None:
            return
        attitude, imu_stamps = bracket
        try:
            masks = []
            for image, info in ((message.rgb,message.rgb_camera_info),
                                (message.depth,message.depth_camera_info)):
                if (image.width,image.height) != (info.width,info.height):
                    raise ValueError('Image/calibration size mismatch')
                # T(imu <- camera) is static mounting only, not navigation TF.
                mount = self.buffer.lookup_transform(self.imu_frame, image.header.frame_id, Time())
                camera = attitude * rotation(mount)
                masks.append(horizon_weights(image.width,image.height,info.k,camera.inv().apply([0,0,1])))
            result = copy.copy(message)
            result.rgb = mask_image(message.rgb,masks[0])
            result.depth = mask_image(message.depth,masks[1])
        except TransformException:
            return
        except ValueError as error:
            self.get_logger().error(str(error), throttle_duration_sec=2.0)
            self.pending = None
            return
        # Prevent features/descriptors from a different image from being reused.
        result.key_points = []; result.points = []; result.descriptors = []
        self.publisher.publish(result)
        self.audit.publish(String(data=json.dumps({'source_stamp_ns':stamp,
            'imu_bracket_ns':imu_stamps, 'retained_fraction':[float(np.mean(x>.99)) for x in masks],
            'replaced_pending_pairs':self.replaced})))
        self.last_source = stamp
        self.pending = None


def main():
    rclpy.init()
    node = ImuStereo()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
