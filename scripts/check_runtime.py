"""Dependency checks only: no simulator, nodes, or actuator publications."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import cv2, numpy, rclpy, torch, rfdetr
from ament_index_python.packages import get_package_prefix
from vessel_semantic_features import StereoFeatures
StereoFeatures(ROOT/'config/slam_profile.yaml')
get_package_prefix('rtabmap_slam')
cache=Path(os.environ['USV_MODEL_CACHE'])
for path in [Path(os.environ['USV_DETECTOR_WEIGHTS']),cache/'WaSR-T/wasr_t/mobile_wasr_t.py',
             cache/'wasrt_mobile_mastr1325.pth',ROOT/'data/vehicle_assets/drones/selene.scn']:
    if not path.is_file():raise SystemExit('Missing dependency: '+str(path))
print('Python, ROS, native helper, vehicle assets and model paths available. No simulator started.')
