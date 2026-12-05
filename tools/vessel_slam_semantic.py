#!/usr/bin/env python3
"""Optional semantic stereo front-end; existing RTAB-Map + IMU owns localisation."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import time
import threading
import math
import signal

from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rtabmap_msgs.msg import RGBDImage
from std_msgs.msg import String
from sensor_msgs.msg import Image
from tf2_ros import TransformException

from vessel_slam_imu_stereo import ImuStereo, mask_image, rotation, stamp_ns
from vessel_semantic_depth import SemanticDepth, save_panel
from vessel_semantic_features import StereoFeatures, exclusion_masks, attach_features
from decoupled_stereo import LatestWorker


class SemanticStereo(ImuStereo):
    def __init__(self):
        # Optional native semantic features reuse the same measured stereo;
        # the established IMU/VO node still owns visual-odometry alignment.
        super().__init__('vessel_slam_semantic', align_visual=False,
                         stereo_topic='/selene/slam/semantic_stereo')
        config = self.declare_parameter('semantic_config', '').value
        self.config = json.loads(Path(config).read_text())
        for key in ('maximum_depth_rate_hz', 'maximum_map_rate_hz'):
            if key in self.config and (not math.isfinite(self.config[key]) or self.config[key] <= 0):
                raise ValueError(f'{key} must be positive and finite')
        feature_config = self.declare_parameter('feature_config', '').value
        self.feature_extractor = StereoFeatures(feature_config,
            threads=self.config.get('native_feature_threads')) if feature_config else None
        self.static_retention = None
        retention = self.config.get('static_feature_retention', {})
        if retention.get('enabled', False):
            if self.feature_extractor is None:
                raise ValueError('Static feature retention requires native stereo features')
            from vessel_static_feature_retention import StaticFeatureRetention
            params = self.feature_extractor.parameters
            self.static_retention = StaticFeatureRetention(retention,
                max_disparity=float(params.get('Stereo/MaxDisparity', 640)),
                min_depth=float(params.get('Vis/MinDepth', 0)),
                min_support=int(params.get('Vis/MinInliers', 15)))
        self.config['_native_semantic_features'] = self.feature_extractor is not None
        self.model = SemanticDepth(self.config)
        self.bridge = CvBridge()
        self.mapper = self.create_publisher(RGBDImage, '/selene/slam/semantic_rgbd', 2)
        # Same metric source, original RGB: object detection must not see a masked image.
        self.navigation = self.create_publisher(RGBDImage, '/selene/slam/navigation_rgbd', 2)
        self.diagnostics = self.create_publisher(String, '/selene/slam/semantic_diagnostics', 20)
        # Existing Stonefish HUD only; these topics never command the boat.
        self.preview = self.create_publisher(Image, '/selene/berth_approach/annotated', 1)
        self.caption = self.create_publisher(String, '/selene/berth_approach/presentation', 1)
        self.pipelined = bool(self.config.get('pipeline_semantic_features', False))
        self.pool = ThreadPoolExecutor(max_workers=2 if self.pipelined else 1)
        self.semantic_future = None
        self.semantic_pending = None
        self.depth_pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.depth_future = None
        self.depth_pending = None
        self.last_metric = -1
        self.last_depth_submitted = -1
        self.last_map_published = -1
        self.received_pairs = 0
        self.pending_received = None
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
        masks = None if self.feature_extractor is not None else self.model.feature_masks(probabilities)
        return message, up, brackets, left, right, probabilities, masks, time.monotonic()-start

    def receive(self, message):
        self.received_pairs += 1
        self.pending_received = (stamp_ns(message.rgb.header.stamp), time.monotonic())
        super().receive(message)

    def segment_features(self, message, up, brackets, base_camera, received_mono=None, camera_rotation=None, prepared=None):
        # Runs in the existing single/latest worker, including subclasses that
        # supply Mobile WaSR-T. It never blocks the ROS subscription callback.
        started = time.monotonic()
        job = self.segment(message, up, brackets) if prepared is None else prepared
        audit = None
        if self.feature_extractor is not None:
            masks = exclusion_masks(job[5], self.config.get('feature_exclusion_probability', .7),
                                    self.config['feature_boundary_margin_px'])
            k = np.asarray(message.rgb_camera_info.k).reshape(3,3)
            baseline = -message.depth_camera_info.p[3]/message.depth_camera_info.p[0]
            retention = getattr(self, 'static_retention', None)
            retention_audit = None
            if retention is not None:
                masks, retention_audit = retention.prepare(job[3], job[4], job[5], masks,
                    k, baseline, camera_rotation, stamp_ns(message.rgb.header.stamp))
            features = self.feature_extractor.extract(job[3],job[4],masks,k,baseline,base_camera)
            if retention is not None:
                retention.remember(features, job[5])
            selected = attach_features(message, features)
            audit = features['audit']
            if retention_audit is not None:
                audit['static_feature_retention'] = retention_audit
            audit.update(excluded_fraction=[float(np.mean(mask == 0)) for mask in masks],
                         source_stamp_ns=stamp_ns(message.rgb.header.stamp),
                         queue_delay_wall_s=started-received_mono if received_mono is not None else None,
                         worker_start_monotonic=started, worker_finish_monotonic=time.monotonic())
            # No-feature frames remain available to the existing depth worker,
            # but must never trigger unmasked feature detection in RTAB-Map.
            job = (selected if selected is not None else message, *job[1:])
        return job, audit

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
        native_features = getattr(self, 'feature_extractor', None) is not None
        if masked and native_features and not message.key_points:
            return
        metric.rgb=mask_image(message.rgb,output['masks'][0]) if masked and not native_features else message.rgb
        metric.depth=self.bridge.cv2_to_imgmsg(output['metric'],encoding='32FC1')
        metric.depth.header=copy.deepcopy(message.rgb.header)
        metric.depth_camera_info=copy.deepcopy(message.rgb_camera_info)
        if not native_features:
            metric.key_points=[];metric.points=[];metric.descriptors=[]
        publisher.publish(metric)

    def process(self):
        self.publish_visual()
        if getattr(self, 'pipelined', False):
            self.pump_semantic_pipeline()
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
            if valid and (source-getattr(self, 'last_map_published', -1))*1e-9 >= 1/self.config.get('maximum_map_rate_hz', float('inf')):
                self.publish_metric(message,output,self.mapper,masked=True)
                self.last_enhanced=source
                self.last_map_published=source
        if self.depth_future is None and self.depth_pending is not None:
            job = self.depth_pending
            source = stamp_ns(job[0].rgb.header.stamp)
            if (source-getattr(self, 'last_depth_submitted', -1))*1e-9 >= 1/self.config.get('maximum_depth_rate_hz', float('inf')):
                self.depth_pending = None
                self.last_depth_submitted = source
                self.depth_future = self.depth_pool.submit(self.work, job)
        if self.future is not None:
            if not self.future.done():
                return
            job, feature_audit = self.future.result()
            message, _, _, _, _, _, masks, segmentation_s = job
            self.future = None
            source = stamp_ns(message.rgb.header.stamp)
            age = (self.get_clock().now().nanoseconds-source)*1e-9
            valid = 0 <= age <= self.config['maximum_source_age_s'] and source > self.last_source
            audit = dict(kind='stereo_features', source_stamp_ns=source, source_age_s=age,
                         published=valid, replaced_pending=self.replaced, segmentation_s=segmentation_s)
            if feature_audit is not None:
                audit.update(feature_audit)
                audit['result_handoff_wall_s'] = time.monotonic()-feature_audit.get('worker_finish_monotonic', time.monotonic())
                audit['received_pairs'] = getattr(self, 'received_pairs', None)
                audit['published'] = valid and feature_audit['retained_features'] > 0
                if not feature_audit['retained_features']:
                    audit['reason'] = 'no_semantically_supported_stereo_features'
            self.diagnostics.publish(String(data=json.dumps(audit)))
            if valid:
                if feature_audit is not None:
                    if feature_audit['retained_features']:
                        self.publisher.publish(message)
                else:
                    stereo = copy.copy(message)
                    stereo.rgb = mask_image(message.rgb, masks[0])
                    stereo.depth = mask_image(message.depth, masks[1])
                    stereo.key_points = []; stereo.points = []; stereo.descriptors = []
                    self.publisher.publish(stereo)
                if self.config.get('publish_preview', True):
                    import cv2
                    classes = job[5][0].argmax(0)
                    colors = np.array([[37, 195, 247], [224, 167, 41], [164, 75, 90]], np.uint8)
                    overlay = cv2.addWeighted(job[3], .65, colors[classes], .35, 0)
                    image = self.bridge.cv2_to_imgmsg(cv2.resize(overlay, (640, 480)), encoding='bgr8')
                    image.header = copy.deepcopy(message.rgb.header)
                    self.preview.publish(image)
                self.depth_pending = job
                self.last_source = source
                self.completed += 1
            if self.completed % 10 == 0 or not valid:
                self.get_logger().info(f"Semantic frames={self.completed}; source_age={age:.3f}; "
                    f"segmentation={segmentation_s:.3f}s; published={valid}")
        if not getattr(self, 'pipelined', False) and self.pending is not None:
            self.submit_latest_input()

    def pump_semantic_pipeline(self):
        # Two independently bounded stages; neither accumulates camera frames.
        # The semantic model histories are still accessed by one job at a time.
        if self.semantic_future is not None and self.semantic_future.done():
            self.semantic_pending = (self.semantic_future.result(), self.semantic_context)
            self.semantic_future = None
        if self.future is None and self.semantic_pending is not None:
            prepared, context = self.semantic_pending
            self.semantic_pending = None
            self.future = self.pool.submit(self.segment_features, *context, prepared=prepared)
        if self.semantic_future is None:
            self.submit_latest_input()

    def submit_latest_input(self):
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
        base_camera = None
        camera_rotation = None
        try:
            for image, info in ((message.rgb, message.rgb_camera_info), (message.depth, message.depth_camera_info)):
                if (image.width, image.height) != (info.width, info.height):
                    raise ValueError('Native image/calibration mismatch')
                mount = self.buffer.lookup_transform(self.imu_frame, image.header.frame_id, Time())
                up.append((attitude*rotation(mount)).inv().apply([0, 0, 1]))
                if camera_rotation is None and getattr(self, 'static_retention', None) is not None:
                    camera_rotation = (attitude*rotation(mount)).as_matrix()
            if self.feature_extractor is not None:
                mount = self.buffer.lookup_transform(self.feature_extractor.frame_id,
                                                    message.rgb.header.frame_id, Time())
                base_camera = np.eye(4)
                base_camera[:3,:3] = rotation(mount).as_matrix()
                p = mount.transform.translation
                base_camera[:3,3] = [p.x,p.y,p.z]
        except TransformException:
            return
        self.pending = None
        self.submitted = source
        received = getattr(self, 'pending_received', None)
        received_mono = received[1] if received and received[0] == source else None
        if self.pipelined:
            self.semantic_context = (message, up, stamps, base_camera, received_mono, camera_rotation)
            self.semantic_future = self.pool.submit(self.segment, message, up, stamps)
        else:
            self.future = self.pool.submit(self.segment_features, message, up, stamps, base_camera, received_mono, camera_rotation)

    def destroy_node(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.depth_pool.shutdown(wait=True, cancel_futures=True)
        self.monocular_worker.close()
        self.evidence_worker.close()
        mobile = getattr(self.model, 'mobile', None)
        if mobile is not None:
            mobile.close()
        super().destroy_node()


def spin_until_stopped(node, stopped, executor):
    """Stop taking messages before destroying handles or the ROS context."""
    executor.add_node(node)
    try:
        while rclpy.ok() and not stopped.is_set():
            executor.spin_once(timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for timer in node.timers:
            timer.cancel()
        executor.shutdown()
        executor.remove_node(node)
        node.destroy_node()


def main():
    # Default rclpy signal handlers invalidate the context asynchronously,
    # potentially while the executor is converting a large stereo message.
    # A signal requests an orderly exit; real runtime exceptions still escape.
    stopped = threading.Event()
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, lambda *_: stopped.set())
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        spin_until_stopped(SemanticStereo(), stopped, SingleThreadedExecutor())
    finally:
        rclpy.try_shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
