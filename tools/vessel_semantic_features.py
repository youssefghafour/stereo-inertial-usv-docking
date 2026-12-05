"""Native RTAB-Map features selected by semantics, never by blackening RGB."""
import copy
import ctypes as ct
from pathlib import Path
import time

import cv2
import numpy as np
import yaml


def exclusion_masks(probabilities, confidence=.7, margin=3):
    """Keep uncertain pixels; exclude confident water/sky and their boundary.

    Classes follow the existing eWaSR/Mobile WaSR-T convention: obstacle=0,
    water=1, sky=2. No horizon test: static structure may be below the camera.
    """
    if not .5 < confidence <= 1 or margin < 0:
        raise ValueError('Invalid semantic exclusion settings')
    result = []
    for p in probabilities:
        p = np.asarray(p)
        if p.ndim != 3 or p.shape[0] != 3 or not np.isfinite(p).all():
            raise ValueError('Invalid semantic probabilities')
        if np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(0), 1, atol=1e-4):
            raise ValueError('Semantic probabilities are not normalized')
        exclude = ((p[1] >= confidence) | (p[2] >= confidence)).astype(np.uint8)
        if margin:
            exclude = cv2.dilate(exclude, np.ones((2*margin+1, 2*margin+1), np.uint8))
        result.append(np.ascontiguousarray((1-exclude)*255, dtype=np.uint8))
    return result


class StereoFeatures:
    def __init__(self, config, library=None, threads=None):
        params = yaml.safe_load(Path(config).read_text())['/selene/slam/stereo_odometry']['ros__parameters']
        # Precomputed features must use the same full-resolution pixels as VO.
        if int(params.get('Odom/ImageDecimation', 1)) != 1:
            raise ValueError('Semantic features require Odom/ImageDecimation=1')
        self.parameters = {k: str(v).lower() if isinstance(v, bool) else str(v)
                           for k, v in params.items() if '/' in k}
        self.settings = ''.join(f'{k}\t{v}\n' for k, v in self.parameters.items()).encode()
        self.frame_id = params.get('frame_id', 'selene/base_link')
        if library is None:
            from ament_index_python.packages import get_package_prefix
            library = Path(get_package_prefix('docking_sim'))/'lib/libvessel_semantic_features.so'
        self.lib = ct.CDLL(str(library))
        self.native_threads = None
        if threads is not None:
            if not isinstance(threads, int) or threads < 1:
                raise ValueError('Native OpenCV thread count must be positive')
            self.lib.selene_feature_threads.argtypes = [ct.c_int]
            self.lib.selene_feature_threads.restype = ct.c_int
            self.native_threads = self.lib.selene_feature_threads(threads)
        array = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.lib.selene_extract_features.argtypes = [array]*4+[ct.c_int]*2+[doubles]*2+[ct.c_char_p,ct.c_char_p,ct.c_int]
        self.lib.selene_extract_features.restype = ct.c_void_p
        for name, result in [('count',ct.c_int),('descriptor_size',ct.c_int),
                             ('keypoints',ct.POINTER(ct.c_float)),('points',ct.POINTER(ct.c_float)),
                             ('descriptors',ct.POINTER(ct.c_ubyte)),('free',None)]:
            fn = getattr(self.lib, 'selene_feature_'+name)
            fn.argtypes = [ct.c_void_p]; fn.restype = result
        self.lib.selene_feature_counts.argtypes = [ct.c_void_p,ct.POINTER(ct.c_int)]
        self.lib.selene_feature_counts.restype = None

    def extract(self, left, right, masks, k, baseline, base_camera):
        start = time.monotonic()
        left, right = [np.ascontiguousarray(x) for x in (left,right)]
        masks = [np.ascontiguousarray(x) for x in masks]
        k = np.asarray(k).reshape(3,3); mount = np.asarray(base_camera, dtype=np.float64)
        if left.dtype != np.uint8 or right.dtype != np.uint8 or left.ndim != 3 or left.shape[-1] != 3 or left.shape != right.shape:
            raise ValueError('Expected equal BGR8 stereo images')
        if any(m.dtype != np.uint8 or m.shape != left.shape[:2] for m in masks) or len(masks) != 2:
            raise ValueError('Mask/image size mismatch')
        if not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0 or abs(baseline-.12)>1e-5:
            raise ValueError('Invalid stereo intrinsics/baseline')
        if mount.shape != (4,4) or not np.isfinite(mount).all() or not np.allclose(mount[3],[0,0,0,1]):
            raise ValueError('Invalid static camera mounting')
        camera = np.array([k[0,0],k[1,1],k[0,2],k[1,2],baseline],np.float64)
        error = ct.create_string_buffer(2048)
        ptr = self.lib.selene_extract_features(left,right,*masks,left.shape[1],left.shape[0],
            camera,np.ascontiguousarray(mount[:3]),self.settings,error,len(error))
        if not ptr:
            raise RuntimeError(error.value.decode())
        try:
            n = self.lib.selene_feature_count(ptr)
            counts = (ct.c_int*4)(); self.lib.selene_feature_counts(ptr, counts)
            size = self.lib.selene_feature_descriptor_size(ptr)
            keys = np.ctypeslib.as_array(self.lib.selene_feature_keypoints(ptr),shape=(n*7,)).copy().reshape(n,7) if n else np.empty((0,7),np.float32)
            points = np.ctypeslib.as_array(self.lib.selene_feature_points(ptr),shape=(n*3,)).copy().reshape(n,3) if n else np.empty((0,3),np.float32)
            desc = ct.string_at(self.lib.selene_feature_descriptors(ptr),size) if size else b''
            # Native RTAB-Map feature points are in base_link. Keep their mount
            # with this snapshot so the ROS boundary can export optical points.
            return dict(keypoints=keys, points=points, base_camera=mount.copy(), descriptors=desc, audit=dict(
                selected_keypoints=counts[0], descriptors=counts[1], metric_features=counts[2],
                right_semantic_rejections=counts[3], retained_features=n,
                native_points_frame=self.frame_id, ros_points_frame='left_camera_optical',
                feature_processing_s=time.monotonic()-start, original_pixels_unchanged=True,
                native_opencv_threads=self.native_threads))
        finally:
            self.lib.selene_feature_free(ptr)


def attach_features(message, features):
    """Export optical-frame points; ROS applies camera->base exactly once.

    generateKeypoints3D() already applied base_camera in the native helper.
    RGBDImage.points, unlike core SensorData keypoints3D, expects camera-frame
    coordinates. Undo the mount here, preserving native points for core users.
    Both original RGB buffers, calibration and source timestamps stay intact.
    """
    from rtabmap_msgs.msg import KeyPoint, Point2f, Point3f
    if len(features['keypoints']) == 0:
        # Empty RGBDImage features cause RTAB-Map to detect again on all pixels.
        # Do not accidentally bypass semantic exclusion through that fallback.
        return None
    result = copy.copy(message)
    result.key_points = [KeyPoint(pt=Point2f(x=float(k[0]),y=float(k[1])), size=float(k[2]),
        angle=float(k[3]), response=float(k[4]), octave=int(k[5]), class_id=int(k[6]))
        for k in features['keypoints']]
    mount = features['base_camera']
    optical_points = (features['points'] - mount[:3, 3]) @ mount[:3, :3]
    result.points = [Point3f(x=float(q[0]),y=float(q[1]),z=float(q[2])) for q in optical_points]
    result.descriptors = list(features['descriptors'])
    return result
