#!/usr/bin/env python3
"""Publish synchronized Selene stereo images with visual weather approximations."""

import copy
import signal
import time

from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from site_weather_effects import (
    apply_weather,
    build_weather_layers,
    EFFECT_NAMES,
    validate_effects,
)


class YoussefWeatherNode(Node):
    """Apply one deterministic screen-space weather field to a stereo pair."""

    def __init__(self):
        super().__init__('youssef_weather')
        for name in EFFECT_NAMES:
            self.declare_parameter(name, 0.0)
        self.declare_parameter('input_prefix', '/selene/sensors/stereo_native')
        self.declare_parameter('output_prefix', '/selene/sensors/stereo_weather')
        self.declare_parameter('queue_size', 3)
        self.declare_parameter('pair_tolerance_s', 0.025)

        self.effects = validate_effects(
            {name: self.get_parameter(name).value for name in EFFECT_NAMES}
        )
        self.input_prefix = self.get_parameter('input_prefix').value.rstrip('/')
        self.output_prefix = self.get_parameter('output_prefix').value.rstrip('/')
        if not self.input_prefix or not self.output_prefix:
            raise ValueError('input_prefix and output_prefix must be non-empty')
        if self.input_prefix == self.output_prefix:
            raise ValueError('input_prefix and output_prefix must differ')

        queue_size = int(self.get_parameter('queue_size').value)
        tolerance = float(self.get_parameter('pair_tolerance_s').value)
        if not 1 <= queue_size <= 20:
            raise ValueError('queue_size must be in [1, 20]')
        if not 0.0 < tolerance <= 0.25:
            raise ValueError('pair_tolerance_s must be in (0, 0.25]')

        self.image_publishers = {}
        self.info_publishers = {}
        self.info_subscriptions = []
        for side in ('left', 'right'):
            self.image_publishers[side] = self.create_publisher(
                Image, f'{self.output_prefix}/{side}/image_raw',
                qos_profile_sensor_data,
            )
            self.info_publishers[side] = self.create_publisher(
                CameraInfo, f'{self.output_prefix}/{side}/camera_info',
                qos_profile_sensor_data,
            )
            self.info_subscriptions.append(self.create_subscription(
                CameraInfo,
                f'{self.input_prefix}/{side}/camera_info',
                lambda message, camera_side=side: self.info_publishers[
                    camera_side
                ].publish(message),
                qos_profile_sensor_data,
            ))

        self.image_subscribers = [
            Subscriber(
                self, Image, f'{self.input_prefix}/{side}/image_color',
                qos_profile=qos_profile_sensor_data,
            )
            for side in ('left', 'right')
        ]
        self.synchronizer = ApproximateTimeSynchronizer(
            self.image_subscribers, queue_size, tolerance
        )
        self.synchronizer.registerCallback(self._pair)

        self.pair_count = 0
        self.processing_seconds = 0.0
        self.stats_started = time.monotonic()
        self.warned_format = False
        self.create_timer(5.0, self._report)
        self.get_logger().info(
            'Visual weather input=%s output=%s effects=%s queue=%d tolerance=%.3fs'
            % (
                self.input_prefix,
                self.output_prefix,
                self.effects,
                queue_size,
                tolerance,
            )
        )

    @staticmethod
    def _stamp_ns(message):
        return (
            int(message.header.stamp.sec) * 1_000_000_000
            + int(message.header.stamp.nanosec)
        )

    @staticmethod
    def _decode_rgb(message):
        if message.encoding not in ('rgb8', 'bgr8'):
            raise ValueError(f'unsupported image encoding {message.encoding!r}')
        expected_step = int(message.width) * 3
        if message.step < expected_step:
            raise ValueError('image step is smaller than width * 3')
        byte_count = int(message.step) * int(message.height)
        if len(message.data) < byte_count:
            raise ValueError('image data is shorter than height * step')
        rows = np.frombuffer(
            message.data, dtype=np.uint8, count=byte_count
        ).reshape(int(message.height), int(message.step))
        pixels = rows[:, :expected_step].reshape(
            int(message.height), int(message.width), 3
        )
        if message.encoding == 'bgr8':
            pixels = pixels[..., ::-1]
        return np.ascontiguousarray(pixels)

    @staticmethod
    def _encode(message, rgb):
        expected_step = int(message.width) * 3
        byte_count = int(message.step) * int(message.height)
        rows = np.frombuffer(
            message.data, dtype=np.uint8, count=byte_count
        ).copy().reshape(int(message.height), int(message.step))
        encoded = rgb if message.encoding == 'rgb8' else rgb[..., ::-1]
        rows[:, :expected_step] = encoded.reshape(int(message.height), expected_step)

        output = Image()
        output.header = copy.deepcopy(message.header)
        output.height = message.height
        output.width = message.width
        output.encoding = message.encoding
        output.is_bigendian = message.is_bigendian
        output.step = message.step
        output.data = rows.tobytes()
        return output

    def _pair(self, left, right):
        started = time.perf_counter()
        if (
            left.height != right.height
            or left.width != right.width
            or left.encoding != right.encoding
        ):
            if not self.warned_format:
                self.get_logger().error(
                    'Stereo images differ in dimensions or encoding; publishing originals'
                )
                self.warned_format = True
            self.image_publishers['left'].publish(left)
            self.image_publishers['right'].publish(right)
            return

        if not any(self.effects.values()):
            self.image_publishers['left'].publish(left)
            self.image_publishers['right'].publish(right)
        else:
            try:
                left_rgb = self._decode_rgb(left)
                right_rgb = self._decode_rgb(right)
                layers = build_weather_layers(
                    int(left.height),
                    int(left.width),
                    self.effects,
                    self._stamp_ns(left),
                )
                self.image_publishers['left'].publish(
                    self._encode(
                        left, apply_weather(left_rgb, self.effects, layers)
                    )
                )
                self.image_publishers['right'].publish(
                    self._encode(
                        right, apply_weather(right_rgb, self.effects, layers)
                    )
                )
            except ValueError as error:
                if not self.warned_format:
                    self.get_logger().error(
                        f'{error}; publishing original stereo images'
                    )
                    self.warned_format = True
                self.image_publishers['left'].publish(left)
                self.image_publishers['right'].publish(right)

        self.pair_count += 1
        self.processing_seconds += time.perf_counter() - started

    def _report(self):
        elapsed = time.monotonic() - self.stats_started
        if elapsed <= 0.0 or self.pair_count == 0:
            return
        self.get_logger().info(
            'weather pairs=%d rate=%.2f Hz mean_processing=%.2f ms'
            % (
                self.pair_count,
                self.pair_count / elapsed,
                1000.0 * self.processing_seconds / self.pair_count,
            )
        )


def main():
    rclpy.init()
    node = YoussefWeatherNode()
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
