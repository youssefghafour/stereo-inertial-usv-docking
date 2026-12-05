#!/usr/bin/env python3
"""Optional semantic stereo front-end; existing RTAB-Map + IMU owns localisation."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import time
import threading

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.time import Time
from rtabmap_msgs.msg import RGBDImage
from std_msgs.msg import String
from sensor_msgs.msg import Image
from tf2_ros import TransformException

from vessel_slam_imu_stereo import ImuStereo, mask_image, rotation, stamp_ns
from vessel_semantic_depth import SemanticDepth, save_panel
from decoupled_stereo import LatestWorker


class SemanticStereo(ImuStereo):
    def __init__(self):
        # Neural inference supplies the mapper, never throttles stereo VO or
        # publishes an alternative visual-odometry datum.
        super().__init__('vessel_slam_semantic', align_visual=False,
                         stereo_topic='/selene/slam/semantic_stereo')
        config = self.declare_parameter('semantic_config', '').value
        self.config = json.loads(Path(config).read_text())
        self.model = SemanticDepth(self.config)
        self.bridge = CvBridge()
        self.mapper = self.create_publisher(RGBDImage, '/selene/slam/semantic_rgbd', 2)
        # Same metric source, original RGB: object detection must not see a masked image.
        self.navigation = self.create_publisher(RGBDImage, '/selene/slam/navigation_rgbd', 2)
        self.diagnostics = self.create_publisher(String, '/selene/slam/semantic_diagnostics', 20)
        # Existing Stonefish HUD only; these topics never command the boat.
        self.preview = self.create_publisher(Image, '/selene/berth_approach/annotated', 1)
        self.caption = self.create_publisher(String, '/selene/berth_approach/presentation', 1)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.depth_pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.depth_future = None
        self.depth_pending = None
        self.last_metric = -1
        self.evidence = self.declare_parameter('semantic_evidence', '').value
        if self.evidence:
            Path(self.evidence).mkdir(parents=True, exist_ok=False)
        self.last_evidence = -float('inf')
        self.submitted = -1
        self.completed = 0
        self.enhanced_lock=threading.Lock()
        self.enhanced_ready=None
        self.last_enhanced=-1
        self.monocular_worker=LatestWorker('semantic_monocular',self.enhance,self.background_error)
        self.evidence_worker=LatestWorker('semantic_evidence',self.save_evidence,self.background_error)
        if self.config.get('warm_before_departure'):
            # Exercise every model/matcher before physics starts. Synthetic
            # results are discarded and are never published or accumulated.
            start=time.monotonic()
            image=np.zeros((1440,1920,3),np.uint8)
            k=np.array([[1321.32664365,0,960],[0,1321.32664365,720],[0,0,1.]])
            self.model.process(image,image,k,.12,np.array([0.,-1.,0.]),np.array([0.,-1.,0.]))
            Path(self.config['warm_ready_file']).write_text(json.dumps(dict(
                warmup_wall_s=time.monotonic()-start,synthetic_results_discarded=True)))

    def segment(self, message, up, brackets):
        start = time.monotonic()
        left = self.bridge.imgmsg_to_cv2(message.rgb, 'bgr8')
        right = self.bridge.imgmsg_to_cv2(message.depth, 'bgr8')
        k = np.asarray(message.rgb_camera_info.k).reshape(3, 3)
        probabilities = (self.model.segment(left, k, up[0]), self.model.segment(right, k, up[1]))
        masks = self.model.feature_masks(probabilities)
        return message, up, brackets, left, right, probabilities, masks, time.monotonic()-start

    def work(self, job):
        message, up, brackets, left, right, probabilities, _, segmentation_s = job
        start = time.monotonic()
        k = np.asarray(message.rgb_camera_info.k).reshape(3, 3)
        baseline = -message.depth_camera_info.p[3]/message.depth_camera_info.p[0]
        result = self.model.process(left, right, k, baseline, *up, segmented=probabilities,stereo_only=True)
        result['audit']['timing']['ewasr_s'] = segmentation_s
        result['audit'].update(source_stamp_ns=stamp_ns(message.rgb.header.stamp),
            imu_bracket_ns=brackets, worker_start_monotonic=start,
            worker_finish_monotonic=time.monotonic())
        return message, result

    def enhance(self, job):
        message,left,measured=job
        result=self.model.enhance(left,measured)
        with self.enhanced_lock:
            self.enhanced_ready=(message,result)
        source=stamp_ns(message.rgb.header.stamp)
        if self.evidence and source*1e-9-self.last_evidence>=self.config['evidence_period_s']:
            self.last_evidence=source*1e-9
            self.evidence_worker.submit((message,left,result))

    def save_evidence(self, job):
        message,left,result=job
        source=stamp_ns(message.rgb.header.stamp)
        name=Path(self.evidence)/f'frame_{source}'
        np.savez_compressed(str(name)+'.npz',**{k:result[k] for k in
            ('metric','stereo','relative','classes','provenance')},
            camera_k=np.asarray(message.rgb_camera_info.k).reshape(3,3),source_stamp_ns=source)
        name.with_suffix('.json').write_text(json.dumps(result['audit'],indent=2))
        save_panel(name.with_suffix('.png'),left,result)

    def background_error(self, job, error):
        self.get_logger().error(f'Semantic background job: {error!r}')

    def publish_metric(self, message, output, publisher, masked):
        metric=copy.copy(message)
        metric.rgb=mask_image(message.rgb,output['masks'][0]) if masked else message.rgb
        metric.depth=self.bridge.cv2_to_imgmsg(output['metric'],encoding='32FC1')
        metric.depth.header=copy.deepcopy(message.rgb.header)
        metric.depth_camera_info=copy.deepcopy(message.rgb_camera_info)
        metric.key_points=[];metric.points=[];metric.descriptors=[]
        publisher.publish(metric)

    def process(self):
        self.publish_visual()
        if self.depth_future is not None and self.depth_future.done():
            message, output = self.depth_future.result()
            self.depth_future = None
            source = stamp_ns(message.rgb.header.stamp)
            age = (self.get_clock().now().nanoseconds-source)*1e-9
            valid = 0 <= age <= self.config['maximum_source_age_s'] and source > self.last_metric
            audit = dict(output['audit'], kind='metric_navigation', source_age_s=age, published=valid)
            self.diagnostics.publish(String(data=json.dumps(audit)))
            if self.config.get('publish_preview', True):
                self.caption.publish(String(data='STEREO / IMU SLAM\neWaSR water mask + DA-V2\n'
                'Source age: %.2f s\nMetric fit: %s\nWater is NOT marked free\nPose: Stereo/IMU only' %
                (age, audit['metric_fit']['reason'])))
            if valid:
                self.publish_metric(message,output,self.navigation,masked=False)
                self.last_metric = source
                left=self.bridge.imgmsg_to_cv2(message.rgb,'bgr8')
                self.monocular_worker.submit((message,left,output))
            self.get_logger().info(f"Measured stereo age={age:.3f}; water_removed="
                f"{audit['stereo_points_removed_as_water']}; fit={audit['metric_fit']['reason']}; published={valid}",
                throttle_duration_sec=2.)
        with self.enhanced_lock:
            enhanced,self.enhanced_ready=self.enhanced_ready,None
        if enhanced is not None:
            message,output=enhanced
            source=stamp_ns(message.rgb.header.stamp)
            age=(self.get_clock().now().nanoseconds-source)*1e-9
            valid=0<=age<=self.config['maximum_source_age_s'] and source>self.last_enhanced
            self.diagnostics.publish(String(data=json.dumps(dict(output['audit'],kind='metric_map',
                source_age_s=age,published=valid))))
            if valid:
                self.publish_metric(message,output,self.mapper,masked=True)
                self.last_enhanced=source
        if self.depth_future is None and self.depth_pending is not None:
            job = self.depth_pending
            self.depth_pending = None
            self.depth_future = self.depth_pool.submit(self.work, job)
        if self.future is not None:
            if not self.future.done():
                return
            job = self.future.result()
            message, _, _, _, _, _, masks, segmentation_s = job
            self.future = None
            source = stamp_ns(message.rgb.header.stamp)
            age = (self.get_clock().now().nanoseconds-source)*1e-9
            valid = 0 <= age <= self.config['maximum_source_age_s'] and source > self.last_source
            audit = dict(kind='stereo_features', source_stamp_ns=source, source_age_s=age,
                         published=valid, replaced_pending=self.replaced, segmentation_s=segmentation_s)
            self.diagnostics.publish(String(data=json.dumps(audit)))
            if valid:
                stereo = copy.copy(message)
                stereo.rgb = mask_image(message.rgb, masks[0])
                stereo.depth = mask_image(message.depth, masks[1])
                stereo.key_points = []; stereo.points = []; stereo.descriptors = []
                self.publisher.publish(stereo)
                import cv2
                classes = job[5][0].argmax(0)
                colors = np.array([[37, 195, 247], [224, 167, 41], [164, 75, 90]], np.uint8)
                overlay = cv2.addWeighted(job[3], .65, colors[classes], .35, 0)
                image = self.bridge.cv2_to_imgmsg(cv2.resize(overlay, (640, 480)), encoding='bgr8')
                image.header = copy.deepcopy(message.rgb.header)
                if self.config.get('publish_preview', True):
                    self.preview.publish(image)
                self.depth_pending = job
                self.last_source = source
                self.completed += 1
            if self.completed % 10 == 0 or not valid:
                self.get_logger().info(f"Semantic frames={self.completed}; source_age={age:.3f}; "
                    f"segmentation={segmentation_s:.3f}s; published={valid}")
        message = self.pending
        if message is None or self.imu_frame is None:
            return
        source = stamp_ns(message.rgb.header.stamp)
        if source <= self.submitted or source != stamp_ns(message.depth.header.stamp):
            self.pending = None
            return
        if (source-self.submitted)*1e-9 < 1/self.config['maximum_output_rate_hz']:
            return
        bracket = self.history.at(source)
        if bracket is None:
            return
        attitude, stamps = bracket
        up = []
        try:
            for image, info in ((message.rgb, message.rgb_camera_info), (message.depth, message.depth_camera_info)):
                if (image.width, image.height) != (info.width, info.height):
                    raise ValueError('Native image/calibration mismatch')
                mount = self.buffer.lookup_transform(self.imu_frame, image.header.frame_id, Time())
                up.append((attitude*rotation(mount)).inv().apply([0, 0, 1]))
        except TransformException:
            return
        self.pending = None
        self.submitted = source
        self.future = self.pool.submit(self.segment, message, up, stamps)

    def destroy_node(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.depth_pool.shutdown(wait=True, cancel_futures=True)
        self.monocular_worker.close()
        self.evidence_worker.close()
        super().destroy_node()


def main():
    rclpy.init()
    node = SemanticStereo()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
