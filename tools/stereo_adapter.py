#!/usr/bin/env python3
"""
Pair RGB images and supply stereo projection metadata without changing stamps.

Legacy /boat prefixes and image_raw output remain defaults. image_rect output
requires verification of identity rectification for undistorted parallel cameras.
"""

import copy
import math
import signal

from message_filters import ApproximateTimeSynchronizer, Subscriber, TimeSynchronizer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener


def topic(prefix, side, suffix):
    return f'/{prefix.strip("/")}/{side}/{suffix.strip("/")}'


def calibrated_info(info, image, baseline, side, frame=''):
    """Check native calibration; never invent intrinsics or change image stamps."""
    if image.encoding not in ('rgb8', 'bgr8', 'mono8', 'rgba8', 'bgra8'):
        raise ValueError(f'Unsupported stereo encoding: {image.encoding}')
    if (info.width, info.height) != (image.width, image.height):
        raise ValueError('Image and CameraInfo dimensions disagree')
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError('Stereo baseline must be positive and finite')
    if not np.isfinite(info.k).all() or min(info.k[0], info.k[4]) <= 0:
        raise ValueError('Invalid camera intrinsics')
    result = copy.deepcopy(info)
    result.header = copy.deepcopy(image.header)
    if frame:
        result.header.frame_id = frame
    result.p[3] = -result.p[0] * baseline if side == 'right' else 0.0
    return result


def validate_identity_rectification(left, right, transform, baseline):
    """Identity rectification is valid only for parallel, undistorted pinholes."""
    for info in (left, right):
        if not np.allclose(info.d, 0, atol=1e-12):
            raise ValueError('Distorted images need image_proc rectification')
        if not np.allclose(np.reshape(info.r, (3, 3)), np.eye(3), atol=1e-9):
            raise ValueError('Nonidentity rectification needs image_proc')
        if not np.allclose(
            np.asarray(info.p).reshape(3, 4)[:, :3], np.asarray(info.k).reshape(3, 3)
        ):
            raise ValueError('Native projection and intrinsics disagree')
    if not np.allclose(left.k, right.k):
        raise ValueError('Ideal stereo requires matching intrinsics')
    t, q = transform.translation, transform.rotation
    if not np.allclose([t.x, t.y, t.z], [baseline, 0, 0], atol=1e-6):
        raise ValueError('Optical TF translation disagrees with stereo baseline')
    if not np.allclose([q.x, q.y, q.z], 0, atol=1e-6) or abs(abs(q.w) - 1) > 1e-6:
        raise ValueError('Optical frames are not parallel')


class StereoAdapter(Node):
    def __init__(self):
        super().__init__('stereo_adapter')
        defaults = {
            'baseline': 0.12,
            'input_prefix': '/boat/stereo_native',
            'output_prefix': '/boat/stereo',
            'input_image': 'image_color',
            'output_image': 'image_raw',
            'pair_tolerance_s': 0.025,
            'queue_size': 10,
            'left_frame': '',
            'right_frame': '',
            'validate_rectification': False,
            'exact_sync': False,
            'reliable_input': False,
        }
        self.cfg = {k: self.declare_parameter(k, v).value for k, v in defaults.items()}
        if not 0 < self.cfg['pair_tolerance_s'] <= 0.1 or self.cfg['queue_size'] < 1:
            raise ValueError('Invalid stereo synchronization bounds')
        if 'rect' in self.cfg['output_image'] and not self.cfg['validate_rectification']:
            raise ValueError('image_rect requires validated rectification')
        self.info, self.pubs, self.subs = {}, {}, []
        self.pairs, self.max_pair_delta = 0, 0.0
        self.image_counts = {'left': 0, 'right': 0}
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        input_qos = (
            QoSProfile(depth=self.cfg['queue_size'], reliability=ReliabilityPolicy.RELIABLE)
            if self.cfg['reliable_input']
            else qos_profile_sensor_data
        )
        for side in ('left', 'right'):
            self.subs.append(
                self.create_subscription(
                    CameraInfo,
                    topic(self.cfg['input_prefix'], side, 'camera_info'),
                    lambda m, s=side: self.info.update({s: m}),
                    input_qos,
                )
            )
            self.pubs[side] = (
                self.create_publisher(
                    Image, topic(self.cfg['output_prefix'], side, self.cfg['output_image']), 10
                ),
                self.create_publisher(
                    CameraInfo, topic(self.cfg['output_prefix'], side, 'camera_info'), 10
                ),
            )
        self.images = [
            Subscriber(
                self,
                Image,
                topic(self.cfg['input_prefix'], s, self.cfg['input_image']),
                qos_profile=input_qos,
            )
            for s in ('left', 'right')
        ]
        for side, subscriber in zip(('left', 'right'), self.images):
            subscriber.registerCallback(self.count_image, side)
        self.sync = (
            TimeSynchronizer(self.images, self.cfg['queue_size'])
            if self.cfg['exact_sync']
            else ApproximateTimeSynchronizer(
                self.images, self.cfg['queue_size'], self.cfg['pair_tolerance_s']
            )
        )
        self.sync.registerCallback(self.pair)
        self.create_timer(10.0, self.report)

    def report(self):
        self.get_logger().info(
            f'stereo pairs={self.pairs}, inputs={self.image_counts}, '
            f'max native stamp delta={self.max_pair_delta:.6f}s'
        )

    def count_image(self, message, side):
        self.image_counts[side] += 1

    def pair(self, left, right):
        if len(self.info) != 2:
            return
        try:
            infos = {
                side: calibrated_info(
                    self.info[side], img, self.cfg['baseline'], side, self.cfg[side + '_frame']
                )
                for side, img in (('left', left), ('right', right))
            }
            if self.cfg['validate_rectification']:
                transform = self.tf.lookup_transform(
                    infos['left'].header.frame_id,
                    infos['right'].header.frame_id,
                    rclpy.time.Time(),
                ).transform
                validate_identity_rectification(
                    infos['left'], infos['right'], transform, self.cfg['baseline']
                )
        except (ValueError, TransformException) as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.0)
            return
        for side, img in (('left', left), ('right', right)):
            img.header.frame_id = infos[side].header.frame_id
            self.pubs[side][0].publish(img)
            self.pubs[side][1].publish(infos[side])
        delta = abs(
            (left.header.stamp.sec - right.header.stamp.sec)
            + (left.header.stamp.nanosec - right.header.stamp.nanosec) * 1e-9
        )
        self.max_pair_delta = max(self.max_pair_delta, delta)
        self.pairs += 1


def main():
    rclpy.init()
    node = StereoAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
