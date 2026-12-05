"""Semantic selection must not corrupt stereo pixels or bypass native thresholds."""
from pathlib import Path
import copy
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from vessel_semantic_features import StereoFeatures, exclusion_masks, attach_features


def test_confident_water_and_sky_only_not_below_horizon():
    p = np.full((3,80,100),1/3,np.float32)
    p[:, :20] = np.array([.01,.01,.98])[:,None,None]
    p[:, 60:, :40] = np.array([.01,.98,.01])[:,None,None]
    p[:, 60:, 60:] = np.array([.98,.01,.01])[:,None,None]
    before = p.copy();mask = exclusion_masks([p],.7,3)[0]
    assert not mask[:20].any() and not mask[60:,:40].any()
    assert mask[65:,65:].min() == 255  # Static post below horizon.
    assert mask[30:50].min() == 255  # Uncertain does not mean water.
    np.testing.assert_array_equal(p,before)


def test_no_mask_boundary_can_create_features():
    extractor = native()
    left=np.full((120,160,3),110,np.uint8);right=left.copy()
    mask=np.zeros((120,160),np.uint8);mask[:60]=255
    result=extractor.extract(left,right,[mask,mask],K(),.12,np.eye(4))
    assert result['audit']['selected_keypoints']==0 and len(result['keypoints'])==0
    assert np.all(left==110) and np.all(right==110)


def K():
    return np.array([[120.,0,80],[0,120,60],[0,0,1]])


def test_native_opencv_thread_limit_is_explicit_not_python_wheel_setting():
    library = os.environ.get('SELENE_FEATURE_TEST_LIBRARY')
    if not library:
        pytest.skip('Native helper required')
    extractor = StereoFeatures(ROOT/'config/vessel_stereo_waves.yaml', library, threads=1)
    assert extractor.native_threads == 1
    assert extractor.lib.selene_feature_threads(0) == 1


def native():
    library=os.environ.get('SELENE_FEATURE_TEST_LIBRARY')
    if not library:
        pytest.skip('Set SELENE_FEATURE_TEST_LIBRARY to the built native helper')
    return StereoFeatures(ROOT/'config/vessel_stereo_waves.yaml',library)


def test_both_views_filter_correspondences_and_preserve_original_pixels():
    extractor=native();rng=np.random.default_rng(8)
    gray=rng.integers(0,256,(120,160),dtype=np.uint8)
    gray=cv2.GaussianBlur(gray,(3,3),0)
    left=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    right=np.zeros_like(left);right[:,:-8]=left[:,8:]
    before_l=left.copy();before_r=right.copy()
    lm=np.full(gray.shape,255,np.uint8);rm=lm.copy()
    kept=extractor.extract(left,right,[lm,rm],K(),.12,np.eye(4))
    assert len(kept['keypoints'])>15
    rejected=extractor.extract(left,right,[lm,np.zeros_like(rm)],K(),.12,np.eye(4))
    assert rejected['audit']['right_semantic_rejections']>15
    assert not len(rejected['keypoints']) and attach_features(None,rejected) is None
    excluded=extractor.extract(left,right,[np.zeros_like(lm),rm],K(),.12,np.eye(4))
    assert not len(excluded['keypoints'])
    np.testing.assert_array_equal(left,before_l);np.testing.assert_array_equal(right,before_r)


def test_feature_packet_preserves_stamps_calibration_and_rgb_bytes():
    pytest.importorskip('rclpy')
    from rtabmap_msgs.msg import RGBDImage
    from rclpy.serialization import serialize_message, deserialize_message
    msg=RGBDImage();msg.header.stamp.sec=42
    for image in (msg.rgb,msg.depth):
        image.header.stamp=msg.header.stamp;image.width=4;image.height=3
        image.step=12;image.encoding='rgb8';image.data=bytes(range(36))
    msg.rgb_camera_info.k=[100.,0.,2.,0.,100.,1.,0.,0.,1.]
    features={'keypoints':np.array([[1,2,3,-1,.1,0,-1]],np.float32),
              'points':np.array([[2,0,1]],np.float32),'base_camera':np.eye(4),'descriptors':b'abcd'}
    before=copy.deepcopy(msg);result=attach_features(msg,features)
    restored=deserialize_message(serialize_message(result),RGBDImage)
    assert restored.rgb==msg.rgb and restored.depth==msg.depth
    assert restored.rgb_camera_info==msg.rgb_camera_info and restored.header==msg.header
    assert len(restored.key_points)==len(restored.points)==1
    assert bytes(restored.descriptors)==features['descriptors']
    assert msg==before


def test_invalid_probabilities_and_calibration_do_not_fall_back_to_raw():
    with pytest.raises(ValueError):exclusion_masks([np.full((3,2,2),np.nan)])
    with pytest.raises(ValueError):exclusion_masks([np.ones((3,2,2))])
    extractor=native();image=np.zeros((120,160,3),np.uint8);mask=np.ones((120,160),np.uint8)
    with pytest.raises(ValueError,match='baseline'):
        extractor.extract(image,image,[mask,mask],K(),.2,np.eye(4))


def test_mapping_reuses_stereo_features_without_painting_rgb():
    pytest.importorskip('rclpy')
    from types import SimpleNamespace as NS
    from cv_bridge import CvBridge
    from rtabmap_msgs.msg import RGBDImage,KeyPoint,Point3f
    from vessel_slam_semantic import SemanticStereo
    msg=RGBDImage();bridge=CvBridge()
    msg.rgb=bridge.cv2_to_imgmsg(np.full((4,5,3),99,np.uint8),encoding='bgr8')
    msg.key_points=[KeyPoint()];msg.points=[Point3f()];msg.descriptors=[1,2,3]
    published=[];node=NS(feature_extractor=object(),bridge=bridge)
    output={'metric':np.full((4,5),2,np.float32),'masks':[np.zeros((4,5))]}
    SemanticStereo.publish_metric(node,msg,output,NS(publish=published.append),masked=True)
    assert published[0].rgb==msg.rgb and published[0].key_points==msg.key_points
    assert published[0].points==msg.points and published[0].descriptors==msg.descriptors
    msg.key_points=[]
    SemanticStereo.publish_metric(node,msg,output,NS(publish=published.append),masked=True)
    assert len(published)==1  # Never request unmasked re-extraction from an empty packet.


@pytest.mark.parametrize('exclude_all',[False,True])
def test_worker_and_timer_publish_only_native_features_on_original_pair(exclude_all):
    pytest.importorskip('rclpy')
    from concurrent.futures import Future
    from types import SimpleNamespace as NS
    import threading
    from cv_bridge import CvBridge
    from rtabmap_msgs.msg import RGBDImage
    from vessel_slam_semantic import SemanticStereo
    extractor=native();bridge=CvBridge();rng=np.random.default_rng(19)
    left=rng.integers(0,256,(120,160,3),dtype=np.uint8)
    right=np.zeros_like(left);right[:,:-8]=left[:,8:]
    msg=RGBDImage();msg.rgb=bridge.cv2_to_imgmsg(left,'bgr8');msg.depth=bridge.cv2_to_imgmsg(right,'bgr8')
    msg.header.stamp.sec=1;msg.rgb.header=msg.header;msg.depth.header=msg.header
    msg.rgb_camera_info.k=K().ravel().tolist();msg.depth_camera_info.p=[120.,0.,80.,-14.4,0.,120.,60.,0.,0.,0.,1.,0.]
    prob=np.zeros((3,120,160),np.float32);prob[1 if exclude_all else 0]=1.
    probabilities=(prob,prob);before=bytes(msg.rgb.data),bytes(msg.depth.data)
    job=(msg,[],[],left,right,probabilities,[np.ones((120,160))]*2,.01)
    published=[];node=NS(feature_extractor=extractor,config={'feature_boundary_margin_px':3,
        'maximum_source_age_s':1.8,'publish_preview':False},segment=lambda *a:job)
    result=SemanticStereo.segment_features(node,msg,[],[],np.eye(4))
    node.future=Future();node.future.set_result(result)
    node.publish_visual=lambda:None;node.depth_future=None;node.depth_pending=None
    node.enhanced_lock=threading.Lock();node.enhanced_ready=None
    node.last_source=-1;node.replaced=0;node.completed=0
    node.pending=None;node.imu_frame=None;node.bridge=bridge
    node.get_clock=lambda:NS(now=lambda:NS(nanoseconds=1_200_000_000))
    node.diagnostics=NS(publish=lambda msg:None);node.publisher=NS(publish=published.append)
    node.get_logger=lambda:NS(info=lambda *a,**kw:None)
    SemanticStereo.process(node)
    if exclude_all:
        assert not published
    else:
        assert len(published)==1 and len(published[0].key_points)>15
        assert (bytes(published[0].rgb.data),bytes(published[0].depth.data))==before
    assert node.depth_pending is not None  # Mapping/depth processing continues independently.


def camera_mount(tilted=False):
    from scipy.spatial.transform import Rotation
    mount = np.eye(4)
    rotation = Rotation.from_quat([.5, -.5, .5, -.5])
    if tilted:
        rotation = Rotation.from_euler('xyz', [.11, -.19, .07]) * rotation
    mount[:3, :3] = rotation.as_matrix()
    mount[:3, 3] = [.596, .06, .23]
    return mount


@pytest.mark.parametrize('tilted', [False, True])
def test_packet_uses_optical_points_with_nonidentity_camera_mount(tilted):
    pytest.importorskip('rclpy')
    from rtabmap_msgs.msg import RGBDImage
    mount = camera_mount(tilted)
    optical = np.array([[0, 0, 5], [.2, -.3, 2], [-.4, .1, 12]])
    base = optical @ mount[:3, :3].T + mount[:3, 3]
    features = dict(keypoints=np.tile([80, 60, 3, -1, .1, 0, -1], (3, 1)),
                    points=base.copy(), base_camera=mount.copy(), descriptors=b'abcd')
    packet = attach_features(RGBDImage(), features)
    np.testing.assert_allclose([[p.x, p.y, p.z] for p in packet.points], optical, atol=1e-6)
    np.testing.assert_array_equal(features['points'], base)
    np.testing.assert_array_equal(features['base_camera'], mount)


@pytest.mark.parametrize('tilted,metric_depth', [(False, False), (True, False), (False, True)])
def test_actual_ros_converter_applies_mount_once(tmp_path, tilted, metric_depth):
    """Python packet -> CDR -> installed RTAB-Map ROS converter -> core features."""
    pytest.importorskip('rclpy')
    from cv_bridge import CvBridge
    from rclpy.serialization import serialize_message
    from rtabmap_msgs.msg import RGBDImage, Point3f
    probe = os.environ.get('SELENE_FEATURE_ROS_TEST_BINARY')
    if not probe:
        pytest.skip('Set SELENE_FEATURE_ROS_TEST_BINARY to the compiled conversion probe')
    extractor = native()
    rng = np.random.default_rng(21)
    left = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
    right = np.zeros_like(left); right[:, :-8] = left[:, 8:]
    masks = [np.full(left.shape[:2], 255, np.uint8)] * 2
    mount = camera_mount(tilted)
    features = extractor.extract(left, right, masks, K(), .12, mount)
    assert len(features['points']) > 15
    msg = RGBDImage(); msg.header.stamp.sec = 1; msg.header.frame_id = 'left'
    bridge = CvBridge(); msg.rgb = bridge.cv2_to_imgmsg(left, 'bgr8')
    msg.depth = bridge.cv2_to_imgmsg(np.full((120, 160), 1.8, np.float32), '32FC1') if metric_depth else bridge.cv2_to_imgmsg(right, 'bgr8')
    for image in (msg.rgb, msg.depth): image.header = msg.header
    for info in (msg.rgb_camera_info, msg.depth_camera_info):
        info.header = msg.header; info.width = 160; info.height = 120
        info.k = K().ravel().tolist(); info.r = np.eye(3).ravel().tolist()
        info.p = [120., 0., 80., 0., 0., 120., 60., 0., 0., 0., 1., 0.]
    if not metric_depth: msg.depth_camera_info.p[3] = -14.4
    # CDR alignment padding may differ between serializations. Compare message
    # fields and pixel buffers, not unspecified padding bytes.
    before = copy.deepcopy(msg)
    packet = attach_features(msg, features)
    assert msg == before
    assert packet.rgb == msg.rgb and packet.depth == msg.depth
    assert packet.rgb_camera_info == msg.rgb_camera_info
    assert packet.depth_camera_info == msg.depth_camera_info
    fs = cv2.FileStorage(str(tmp_path/'mount.yml'), cv2.FILE_STORAGE_WRITE)
    fs.write('mount', mount); fs.release()

    def convert(message):
        (tmp_path/'packet.cdr').write_bytes(serialize_message(message))
        subprocess.run([probe, str(tmp_path/'packet.cdr'), str(tmp_path/'mount.yml'),
                        str(tmp_path/'converted.yml')], check=True, capture_output=True, text=True)
        fs = cv2.FileStorage(str(tmp_path/'converted.yml'), cv2.FILE_STORAGE_READ)
        points = fs.getNode('points').mat(); fs.release()
        return points

    converted = convert(packet)
    np.testing.assert_allclose(converted, features['points'], atol=3e-6)
    optical = (converted - mount[:3, 3]) @ mount[:3, :3]
    projected = optical[:, :2] / optical[:, 2:3] * [120, 120] + [80, 60]
    np.testing.assert_allclose(projected, features['keypoints'][:, :2], atol=1e-3)
    # Negative control: the old packet really does produce the double mount.
    packet.points = [Point3f(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in features['points']]
    legacy = convert(packet)
    assert np.median(np.linalg.norm(legacy-features['points'], axis=1)) > .5
